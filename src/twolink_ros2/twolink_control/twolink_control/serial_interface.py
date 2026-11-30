#!/usr/bin/env python3
import math
import rclpy
from rclpy.executors import ExternalShutdownException
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from twolink_msgs.msg import XYpos, CMD
import serial
import struct
import sys
import threading
import time


def decode_board_diagnostics(data):
    """Decode a D response; these values must never become robot_state."""
    if len(data) != 32:
        return None
    values = struct.unpack('<8f', data)
    if not all(math.isfinite(value) for value in values) or values[0] != 12345.0:
        return None
    flags = values[1]
    if not flags.is_integer() or not 0 <= flags <= 1023:
        return None
    flags = int(flags)
    if flags & 0xFF not in (ord('C'), ord('J')):
        return None
    motors = []
    for value in values[6:8]:
        if not value.is_integer() or not 0 <= value <= 0xFFFFFF:
            return None
        word = int(value)
        motors.append({
            'status': word & 0xF,
            'enable_requested': bool(word & (1 << 4)),
            'brake_pin': bool(word & (1 << 5)),
            'can_seen': bool(word & (1 << 6)),
            'locked': bool(word & (1 << 7)),
            'can_age_ms': word >> 8,
        })
    return {
        'mode': chr(flags & 0xFF),
        'running': bool(flags & (1 << 8)),
        'relay_pin': bool(flags & (1 << 9)),
        'targets': values[2:4],
        'torques': values[4:6],
        'motors': motors,
    }


class SerialSubscriber(Node):
    def __init__(self):
        super().__init__('serial_interface')
        self.pub_robot_state = self.create_publisher(XYpos, "robot_state", 10)
        self.pub_board_target = self.create_publisher(CMD, "board_target", 10)
        self.pub_serial_stats = self.create_publisher(Float64MultiArray, "serial_stats", 10)
        self.tx_commands = 0
        self.tx_queue_max = 0
        self.rtts = []
        self.duplicates = 0
        self.resyncs = 0
        self.publish_on_receive = bool(self.declare_parameter('publish_on_receive', True).value)
        self.stats_time = time.monotonic()
        self.stats_commands = 0
        self.stats_packets = 0
        self.subscription = self.create_subscription(
            CMD, 'des_value', self.listener_callback, 10)

        # 명령 값
        self.xdes = 0.0
        self.ydes = 0.0
        self.q1des = 0.0
        self.q2des = 0.0
        self.command_received = False

        # 수신된 로봇 상태 (RX 스레드가 갱신)
        self.last_state = None
        self.state_lock = threading.Lock()
        self.rx_bytes = 0
        self.rx_packets = 0
        self.last_packet_time = None
        self.rx_preview = b''
        self.rx_preview_reported = False
        self.last_published_packet = 0
        self.stop_event = threading.Event()
        self.pending_request = None
        self.pending_request_time = 0.0
        self.last_board_diagnostic = None
        self.last_board_diagnostic_time = None
        self.board_diagnostics = self.declare_parameter('board_diagnostics', True).value
        self.park_on_exit = bool(self.declare_parameter('park_on_exit', False).value)
        self.park_q = [float(x) for x in self.declare_parameter('park_q', [0.0, math.pi / 2]).value]
        self.park_speed = float(self.declare_parameter('park_speed', 1.0).value)
        self.diagnostic_period = 1.0 / max(0.1, float(self.declare_parameter('diagnostic_rate', 0.5).value))
        self.pub_board = self.create_publisher(Float64MultiArray, "board_diagnostics", 10)
        # Probe D first: updated firmware can report why a stopped board is
        # not answering R. Older firmware falls back to R after its first reply.
        self.next_diagnostic_time = 0.0

        # 34-byte command/request + 32-byte response fit within 9600 baud at 10 Hz.
        pub_period = 0.1
        port = self.declare_parameter('port', '/dev/ttyACM0').value
        baudrate = self.declare_parameter('baudrate', 9600).value

        try:
            self.ser = serial.Serial(port, baudrate, timeout=0.01, write_timeout=0.2, exclusive=True)
            # Let an old partial command expire (firmware timeout: 100 ms), then
            # discard pending replies before requesting fresh, headerless frames.
            time.sleep(0.15)
            self.ser.reset_input_buffer()
        except serial.SerialException as e:
            busy = 'lock' in str(e).lower() or 'busy' in str(e).lower()
            self.get_logger().error(
                f"Failed to connect to serial port: {e}"
                + ('. Another serial_node (a second bringup?) already uses it; stop it first.' if busy else ''))
            sys.exit(1)

        # RX 스레드 시작
        self.rx_thread = threading.Thread(target=self.rx_loop, daemon=True)
        self.rx_thread.start()

        # 타이머: 주기적으로 TX + publish
        self.timer = None
        self.last_tx_time = 0.0
        self.pub_period = pub_period
        self.command_timer = None
        self.command_rate = 0.0
        self.last_command_time = 0.0
        self.max_command_rate = float(self.declare_parameter('max_command_rate', 50.0).value)
        self.max_state_rate = float(self.declare_parameter('max_state_rate', 100.0).value)
        self.command_rate = float(self.declare_parameter('command_rate', 50.0).value)
        self.set_state_rate(float(self.declare_parameter('state_rate', 50.0).value))
        self.add_on_set_parameters_callback(self.on_parameters)
        self.diagnostic_timer = self.create_timer(2.0, self.report_serial_status)
        self.get_logger().info(
            f'Serial connected: {port}, {baudrate} baud; '
            'joint command J + 8 float32, state request R, diagnostics D, response 32 bytes')

    def set_state_rate(self, rate):
        rate = min(max(rate, 1.0), self.max_state_rate)
        if self.timer is not None:
            self.destroy_timer(self.timer)
        self.pub_period = 1.0 / rate
        self.timer = self.create_timer(self.pub_period, self.tx_and_publish)
        self.set_command_rate(self.command_rate)
        return rate

    def set_command_rate(self, rate):
        if rate > self.max_command_rate:
            self.get_logger().warning(
                f'command_rate {rate:.0f} Hz is above max_command_rate {self.max_command_rate:.0f} Hz; '
                f'using {self.max_command_rate:.0f} Hz.')
            rate = self.max_command_rate
        if self.command_timer is not None:
            self.destroy_timer(self.command_timer)
            self.command_timer = None
        self.command_rate = rate
        if rate > 1.0 / self.pub_period:
            self.command_timer = self.create_timer(1.0 / rate, self.tx_command_only)
        self.get_logger().info(
            f'Joint commands to the board: {max(rate, 1.0 / self.pub_period):.0f} Hz, '
            f'state requests {1.0 / self.pub_period:.0f} Hz, '
            f'state published {"on receive" if self.publish_on_receive else "at the next request"}.')
        return rate

    def on_parameters(self, params):
        for param in params:
            if param.name == 'command_rate':
                if param.value is None or not math.isfinite(float(param.value)) or float(param.value) < 0:
                    return SetParametersResult(successful=False, reason='command_rate must be >= 0')
                if float(param.value) > self.max_command_rate:
                    return SetParametersResult(
                        successful=False, reason=f'above max_command_rate {self.max_command_rate:.0f} Hz')
                self.set_command_rate(float(param.value))
            elif param.name == 'state_rate':
                if param.value is None or not math.isfinite(float(param.value)) or float(param.value) <= 0:
                    return SetParametersResult(successful=False, reason='state_rate must be > 0')
                if float(param.value) > self.max_state_rate:
                    return SetParametersResult(
                        successful=False, reason=f'above max_state_rate {self.max_state_rate:.0f} Hz')
                self.set_state_rate(float(param.value))
            elif param.name == 'diagnostic_rate':
                if param.value is None or not 0.1 <= float(param.value) <= 25.0:
                    return SetParametersResult(successful=False, reason='diagnostic_rate must be 0.1 to 25 Hz')
                self.diagnostic_period = 1.0 / float(param.value)
                self.next_diagnostic_time = 0.0
            elif param.name == 'publish_on_receive':
                self.publish_on_receive = bool(param.value)
            elif param.name in ('max_command_rate', 'max_state_rate'):
                return SetParametersResult(successful=False, reason=f'{param.name} is set at start only')
        return SetParametersResult(successful=True)

    def note_command_sent(self):
        self.tx_commands += 1
        try:
            self.tx_queue_max = max(self.tx_queue_max, int(self.ser.out_waiting))
        except Exception:
            pass

    def publish_serial_stats(self):
        now = time.monotonic()
        span = max(now - self.stats_time, 1e-3)
        with self.state_lock:
            packets = self.rx_packets
            rtts, self.rtts = self.rtts, []
            duplicates, self.duplicates = self.duplicates, 0
        command_hz = (self.tx_commands - self.stats_commands) / span
        state_hz = (packets - self.stats_packets) / span
        new_packets = max(packets - self.stats_packets, 1)
        msg = Float64MultiArray()
        msg.data = [command_hz, float(self.tx_queue_max), state_hz, float(self.command_rate),
                    1e3 * float(sorted(rtts)[len(rtts) // 2]) if rtts else float('nan'),
                    1e3 * float(max(rtts)) if rtts else float('nan'),
                    duplicates / new_packets, float(self.resyncs), 1.0 / self.pub_period,
                    float(self.publish_on_receive)]
        self.pub_serial_stats.publish(msg)
        self.stats_time, self.stats_commands, self.stats_packets = now, self.tx_commands, packets
        self.tx_queue_max = 0
        return command_hz, msg.data[1], state_hz

    def report_serial_status(self):
        command_hz, queue_max, state_hz = self.publish_serial_stats()
        with self.state_lock:
            rx_bytes = self.rx_bytes
            rx_packets = self.rx_packets
            last_packet_time = self.last_packet_time
            rx_preview = self.rx_preview
            state = self.last_state
            board = self.last_board_diagnostic
            board_time = self.last_board_diagnostic_time

        if rx_bytes == 0:
            self.get_logger().warning(
                'RX: 0 bytes received. Firmware sends state only while running; '
                'check board run state, serial port and connection.')
        elif rx_packets == 0 and board is not None:
            self.get_logger().info(
                'Board diagnostics received; waiting for position feedback. '
                + ('Board is not running; the start button begins control.'
                   if not board['running'] else 'Waiting for an R response.'))
        elif rx_packets == 0:
            self.get_logger().warning(
                f'RX: {rx_bytes} bytes, 0 decoded frames. Expected 32 bytes: '
                '8 little-endian float32 values, without header or CRC. '
                'Check firmware, baud rate and frame alignment.')
            if not self.rx_preview_reported:
                self.get_logger().warning(f'RX sample HEX: {rx_preview.hex(" ")}')
                self.get_logger().warning(f'RX sample BYTES: {rx_preview!r}')
                self.rx_preview_reported = True
        else:
            age = time.monotonic() - last_packet_time
            target = (
                f'q1des={self.q1des:.4f}, q2des={self.q2des:.4f}'
                if self.command_received else 'waiting for /des_value')
            status = (
                f'RX: {rx_bytes} bytes, {rx_packets} decoded frames, last frame {age:.2f}s ago; '
                f'q1={state[4]:.4f}, q2={state[5]:.4f}; TX target: {target}; '
                f'TX {command_hz:.1f} commands/s, state {state_hz:.1f} Hz, write queue max {queue_max:.0f} bytes')
            if age > 2.0:
                self.get_logger().warning(status)
            else:
                self.get_logger().info(status)

        if board is not None:
            motors = board['motors']
            motor_text = []
            for index, motor in enumerate(motors, 1):
                age = f"{motor['can_age_ms']}ms" if motor['can_seen'] else 'never'
                motor_text.append(
                    f"M{index}(status=0x{motor['status']:X}, CAN_age={age}, "
                    f"enable_requested={int(motor['enable_requested'])}, "
                    f"brake_pin={int(motor['brake_pin'])}, locked={int(motor['locked'])})")
            status = (
                f"BOARD: mode={board['mode']}, running={int(board['running'])}, "
                f"relay_pin={int(board['relay_pin'])}, "
                f"applied_q1des={board['targets'][0]:.4f}, "
                f"applied_q2des={board['targets'][1]:.4f}, "
                f"torque1={board['torques'][0]:.4f}, torque2={board['torques'][1]:.4f}; "
                + ' '.join(motor_text)
                + f'; report_age={time.monotonic() - board_time:.2f}s')
            unhealthy = (
                not board['running'] or not board['relay_pin']
                or time.monotonic() - board_time > 5.0
                or (self.command_received and board['mode'] != 'J')
                or any(m['status'] >= 8 or not m['can_seen']
                       or m['can_age_ms'] > 500 or m['locked'] for m in motors))
            if unhealthy:
                self.get_logger().warning(status)
            else:
                self.get_logger().info(status)

    # ---------------- Firmware protocol ----------------
    def build_packet(self, request=b'R') -> bytes:
        # Any non-C/J byte requests state when firmware is outside a payload.
        # Do not send zero joint targets before the first keyboard command.
        if not self.command_received:
            return request
        payload = struct.pack(
            '<8f',
            self.xdes, self.ydes, 0.0, 0.0,
            self.q1des, self.q2des, 0.0, 0.0
        )
        # A complete J command does not request feedback by itself.
        return b'J' + payload + request

    def parse_packet(self, data: bytes):
        # sendRobotState(): x, y, vx, vy, q1, q2, dq1, dq2 (no header/CRC).
        if len(data) != 32:
            return None
        values = struct.unpack('<8f', data)
        # A delayed diagnostic record must never be used as joint feedback,
        # even if it arrives while an R response is expected.
        if values[0] == 12345.0 or not all(math.isfinite(value) for value in values):
            return None
        if max(abs(values[4]), abs(values[5])) > 4 * math.pi or max(abs(values[6]), abs(values[7])) > 100.0:
            self.resync_needed = True
            return None
        return values

    def handle_response(self, packet):
        # Only one R/D request is outstanding, so a diagnostic reply cannot be
        # mistaken for position feedback. Keep the slot until decoding finishes.
        with self.state_lock:
            request = self.pending_request
        if request == b'D':
            diagnostic = decode_board_diagnostics(packet)
            with self.state_lock:
                if diagnostic is None:
                    self.board_diagnostics = False
                else:
                    self.last_board_diagnostic = diagnostic
                    self.last_board_diagnostic_time = time.monotonic()
                self.pending_request = None
            if diagnostic is not None:
                diag = Float64MultiArray()
                diag.data = [float(diagnostic['targets'][0]), float(diagnostic['targets'][1]),
                             float(diagnostic['torques'][0]), float(diagnostic['torques'][1]),
                             float(diagnostic['running']), float(diagnostic['motors'][0]['status']),
                             float(diagnostic['motors'][1]['status'])]
                self.pub_board.publish(diag)
                applied = CMD()
                applied.q1des = float(diagnostic['targets'][0])
                applied.q2des = float(diagnostic['targets'][1])
                self.pub_board_target.publish(applied)
            if diagnostic is None:
                self.get_logger().warning(
                    'Board diagnostic response not recognized. Upload the updated '
                    'sketch and DriveWrapper library. Continuing with R state requests.')
        elif request == b'R':
            values = self.parse_packet(packet)
            now = time.monotonic()
            with self.state_lock:
                if values is not None:
                    if self.last_state is not None and tuple(values[4:8]) == tuple(self.last_state[4:8]):
                        self.duplicates += 1
                    self.last_state = values
                    self.rx_packets += 1
                    self.last_packet_time = now
                    self.rtts.append(now - self.pending_request_time)
                self.pending_request = None
            if values is not None and self.publish_on_receive:
                self.publish_state()

    # ---------------- RX 스레드 ----------------
    def rx_loop(self):
        """
        시리얼 수신 전용 스레드:
        - 계속해서 바이트 스트림을 읽고
        - 분할 수신된 바이트를 모아 32바이트씩 해석
        - 헤더/CRC가 없으므로 전송 중 바이트 유실 시 자동 재동기화 불가
        """
        buf = bytearray()

        while not self.stop_event.is_set():
            try:
                # No busy loop while idle; read one byte with the serial timeout.
                n = self.ser.in_waiting
                chunk = self.ser.read(max(1, n))
                if chunk:
                    with self.state_lock:
                        self.rx_bytes += len(chunk)
                        # 최근 원시 바이트를 보관한다. 패킷 경계와 일치하지 않을 수 있다.
                        self.rx_preview = (self.rx_preview + chunk)[-96:]
                    buf.extend(chunk)

                # 패킷 파싱 루프
                while len(buf) >= 32:
                    packet = bytes(buf[:32])
                    del buf[:32]

                    self.handle_response(packet)
                    if getattr(self, 'resync_needed', False):
                        self.resync_needed = False
                        self.resyncs += 1
                        buf.clear()
                        self.ser.reset_input_buffer()
                        self.get_logger().warning(
                            'Implausible state frame: serial stream realigned (frame dropped).')

            except Exception as e:
                if self.stop_event.is_set():
                    break
                self.get_logger().error(f"RX loop error: {e}")
                self.stop_event.wait(0.1)

    # ---------------- TX + Publish ----------------
    def tx_and_publish(self):
        # 1) Complete each reply before issuing a different request type.
        request = None
        now = time.monotonic()
        with self.state_lock:
            if self.pending_request is None:
                request = b'R'
                board_stopped = (
                    self.last_board_diagnostic is not None
                    and not self.last_board_diagnostic['running'])
                if self.board_diagnostics and (board_stopped or now >= self.next_diagnostic_time):
                    request = b'D'
                    self.next_diagnostic_time = now + self.diagnostic_period
                if board_stopped and self.command_received:
                    self.command_received = False
                    self.get_logger().warning(
                        'Board is stopped: the last joint target was dropped; a new /des_value is needed.')
                self.pending_request = request
                self.pending_request_time = now
            elif now - self.pending_request_time >= 0.5:
                # Retry the SAME response type after a lost request/reply.
                # Changing R to D here would make headerless replies ambiguous.
                request = self.pending_request
                self.pending_request_time = now
        if request is not None:
            try:
                packet = request if self.command_timer is not None else self.build_packet(request)
                self.ser.write(packet)
                self.last_tx_time = time.monotonic()
                if packet[:1] == b'J':
                    self.note_command_sent()
            except Exception as e:
                with self.state_lock:
                    self.pending_request = None
                self.get_logger().error(f"TX error: {e}")
                return
        elif self.command_timer is None:
            self.tx_command_only(force=True)

        # 2) 가장 최근 상태값을 읽어와서 publish
        self.publish_state()

    def publish_state(self):
        with self.state_lock:
            state = self.last_state
            packet_number = self.rx_packets
            if state is None or packet_number == self.last_published_packet:
                # Publish only newly received state, not stale cached feedback.
                return
            self.last_published_packet = packet_number

        x, y, xv, yv, q1, q2, q1v, q2v = state

        self.get_logger().debug(
            f"x={x:.4f}, y={y:.4f}, xv={xv:.4f}, yv={yv:.4f}, "
            f"q1={q1:.4f}, q2={q2:.4f}, q1v={q1v:.4f}, q2v={q2v:.4f}"
        )

        msg = XYpos()
        msg.xpos = x
        msg.ypos = y
        msg.xvel = xv
        msg.yvel = yv
        msg.qpos1 = q1
        msg.qpos2 = q2
        msg.qvel1 = q1v
        msg.qvel2 = q2v
        self.pub_robot_state.publish(msg)

    def tx_command_only(self, force=False):
        gap = min(0.04, 0.8 / max(self.command_rate, 1e-3))
        if not self.command_received or (not force and time.monotonic() - self.last_command_time < gap):
            return
        payload = struct.pack('<8f', self.xdes, self.ydes, 0.0, 0.0, self.q1des, self.q2des, 0.0, 0.0)
        try:
            self.ser.write(b'J' + payload)
            self.last_tx_time = time.monotonic()
            self.last_command_time = self.last_tx_time
            self.note_command_sent()
        except Exception as e:
            self.get_logger().error(f"TX error: {e}")

    # ---------------- ROS 콜백 ----------------
    def listener_callback(self, cmd: CMD):
        values = (cmd.xdes, cmd.ydes, cmd.q1des, cmd.q2des)
        if not all(math.isfinite(value) for value in values):
            self.get_logger().warning('Ignoring non-finite /des_value command')
            return
        self.xdes = cmd.xdes
        self.ydes = cmd.ydes
        self.q1des = cmd.q1des
        self.q2des = cmd.q2des
        self.command_received = True

    def park(self):
        log = self.get_logger()
        self.publish_on_receive = False
        with self.state_lock:
            state = self.last_state
            board = self.last_board_diagnostic
        if state is None or not self.command_received:
            log.info('Park: no joint state or no command sent yet; nothing to do.')
            return
        q = [state[4], state[5]]
        if board is not None:
            for j in range(2):
                turns = round((board['targets'][j] - q[j]) / (2 * math.pi))
                if abs(board['targets'][j] - q[j] - 2 * math.pi * turns) < 1.2:
                    q[j] += 2 * math.pi * turns
        else:
            q = [self.q1des + math.remainder(q[0] - self.q1des, 2 * math.pi),
                 self.q2des + math.remainder(q[1] - self.q2des, 2 * math.pi)]
        delta = [self.park_q[j] - q[j] for j in range(2)]
        if max(abs(d) for d in delta) < 0.02:
            log.info('Park: already at the park pose.')
            return
        duration = max(1.0, 1.5 * max(abs(d) for d in delta) / self.park_speed)
        log.warning(f'Park: moving to ({self.park_q[0]:+.3f}, {self.park_q[1]:+.3f}) from ({q[0]:+.3f}, {q[1]:+.3f}) '
                    f'in {duration:.1f} s (unwinding the cable). Keep the e-stop in reach.')
        t0 = time.monotonic()
        while True:
            s = min(1.0, (time.monotonic() - t0) / duration)
            k = 3 * s * s - 2 * s * s * s
            target = [q[j] + delta[j] * k for j in range(2)]
            with self.state_lock:
                request = self.pending_request is None
                if request:
                    self.pending_request, self.pending_request_time = b'R', time.monotonic()
            self.ser.write(b'J' + struct.pack('<8f', 0.0, 0.0, 0.0, 0.0, target[0], target[1], 0.0, 0.0)
                           + (b'R' if request else b''))
            time.sleep(0.02)
            with self.state_lock:
                if self.pending_request is not None and time.monotonic() - self.pending_request_time > 0.5:
                    self.pending_request = None
            with self.state_lock:
                now_state = self.last_state
            measured = [now_state[4], now_state[5]]
            error = max(abs(math.remainder(measured[j] - target[j], 2 * math.pi)) for j in range(2))
            if error > 1.2:
                hold = [target[j] + math.remainder(measured[j] - target[j], 2 * math.pi) for j in range(2)]
                self.ser.write(b'J' + struct.pack('<8f', 0.0, 0.0, 0.0, 0.0, hold[0], hold[1], 0.0, 0.0) + b'R')
                log.error('Park: the robot does not follow (error > 1.2 rad); holding where it is.')
                return
            if s >= 1.0:
                break
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            with self.state_lock:
                now_state = self.last_state
            if max(abs(math.remainder(now_state[4 + j] - self.park_q[j], 2 * math.pi)) for j in range(2)) < 0.03:
                break
            time.sleep(0.05)
        log.info('Park: done.')

    def destroy_node(self):
        self.stop_event.set()
        self.rx_thread.join(timeout=1.0)
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SerialSubscriber()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    if node.park_on_exit:
        try:
            node.park()
        except Exception as e:
            node.get_logger().error(f'Park failed: {e}')
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()

