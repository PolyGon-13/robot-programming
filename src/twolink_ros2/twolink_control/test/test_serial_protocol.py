"""Check the serial contract used by arduino/simplerobot_control.ino."""

from collections import deque
import struct
import threading
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest

from twolink_control import serial_interface


# Actual 32-byte board response captured while debugging this connection.
STATE_SAMPLE = bytes.fromhex(
    '1d 1e 51 bd 3d b2 50 3d 72 5b f4 b9 8e b1 50 39 '
    '48 28 46 40 2a 4a 29 c0 00 10 a0 3b 00 10 a0 3b')


def make_bridge():
    """Exercise callbacks without starting ROS or opening a hardware port."""
    logger = Mock()
    bridge = SimpleNamespace(
        xdes=0.0, ydes=0.0, q1des=0.0, q2des=0.0,
        command_received=False, state_lock=threading.Lock(),
        stop_event=threading.Event(), last_state=None, rx_bytes=0,
        rx_packets=0, last_packet_time=None, rx_preview=b'',
        rx_preview_reported=False, last_published_packet=0,
        pending_request=None, pending_request_time=0.0, board_diagnostics=True,
        next_diagnostic_time=float('inf'), last_board_diagnostic=None,
        last_board_diagnostic_time=None,
        pub_robot_state=Mock(), pub_board_target=Mock(), pub_serial_stats=Mock(), pub_board=Mock(), diagnostic_period=2.0,
        tx_commands=0, tx_queue_max=0, stats_time=0.0, stats_commands=0, stats_packets=0,
        pub_period=0.1, command_timer=None, timer=None, max_state_rate=100.0, rtts=[], duplicates=0, resyncs=0,
        publish_on_receive=False, command_rate=0.0, max_command_rate=20.0, last_tx_time=0.0, last_command_time=0.0,
        create_timer=Mock(side_effect=lambda period, callback: ('timer', period)), destroy_timer=Mock(),
        get_logger=lambda: logger)
    for name in ('build_packet', 'parse_packet', 'listener_callback',
                 'rx_loop', 'handle_response', 'tx_and_publish', 'report_serial_status',
                 'set_command_rate', 'on_parameters', 'note_command_sent', 'publish_serial_stats',
                 'tx_command_only', 'set_state_rate', 'publish_state'):
        setattr(bridge, name, MethodType(
            getattr(serial_interface.SerialSubscriber, name), bridge))
    return bridge


def test_startup_only_requests_state():
    assert make_bridge().build_packet() == b'R'


def test_joint_command_matches_firmware_and_requests_feedback():
    bridge = make_bridge()
    bridge.listener_callback(SimpleNamespace(
        xdes=0.0, ydes=0.0, q1des=3.0, q2des=-2.5))
    packet = bridge.build_packet()

    # Firmware accepts J followed by exactly 8 floats; a separate non-C/J
    # byte is needed to set sendflag after completing the command.
    assert len(packet) == 34
    assert packet[:1] == b'J'
    assert struct.unpack('<8f', packet[1:33]) == (
        0.0, 0.0, 0.0, 0.0, 3.0, -2.5, 0.0, 0.0)
    assert packet[33:] == b'R'


def test_decode_real_board_capture():
    state = make_bridge().parse_packet(STATE_SAMPLE)
    assert state == pytest.approx((
        -0.0510541089, 0.0509512313, -0.0004660744, 0.0001990257,
        3.0962085724, -2.6451516151, 0.0048847198, 0.0048847198))


@pytest.mark.parametrize('packet', [
    b'', STATE_SAMPLE[:-1], STATE_SAMPLE + b'\0',
    struct.pack('<8f', float('nan'), 0, 0, 0, 0, 0, 0, 0),
    struct.pack('<8f', 0, 0, 0, 0, float('inf'), 0, 0, 0),
])
def test_reject_incomplete_or_nonfinite_state(packet):
    assert make_bridge().parse_packet(packet) is None


def test_nonfinite_command_does_not_enable_joint_control():
    bridge = make_bridge()
    bridge.listener_callback(SimpleNamespace(
        xdes=0.0, ydes=0.0, q1des=float('nan'), q2des=0.0))
    assert bridge.build_packet() == b'R'


def test_rx_preserves_split_and_combined_frames(monkeypatch):
    bridge = make_bridge()
    frames = []
    bridge.handle_response = frames.append
    second = struct.pack('<8f', 0, 0, 0, 0, 1.0, -1.0, 0, 0)
    chunks = deque([
        STATE_SAMPLE[:5], STATE_SAMPLE[5:19],
        STATE_SAMPLE[19:] + second + STATE_SAMPLE[:7],
        STATE_SAMPLE[7:],
    ])

    class FakeSerial:
        @property
        def in_waiting(self):
            return len(chunks[0]) if chunks else 0

        def read(self, count):
            if not chunks:
                bridge.stop_event.set()
                return b''
            chunk = chunks.popleft()
            assert count == len(chunk)
            return chunk

    bridge.ser = FakeSerial()
    monkeypatch.setattr(serial_interface.rclpy, 'ok', lambda: True)
    bridge.rx_loop()
    assert frames == [STATE_SAMPLE, second, STATE_SAMPLE]
    assert bridge.rx_bytes == 96


def test_only_new_feedback_is_published():
    bridge = make_bridge()
    bridge.ser = Mock()
    bridge.last_state = bridge.parse_packet(STATE_SAMPLE)
    bridge.rx_packets = 1
    bridge.tx_and_publish()
    bridge.tx_and_publish()

    bridge.pub_robot_state.publish.assert_called_once()
    message = bridge.pub_robot_state.publish.call_args.args[0]
    assert message.qpos1 == pytest.approx(3.0962085724)
    assert message.qpos2 == pytest.approx(-2.6451516151)
    assert all(call.args == (b'R',) for call in bridge.ser.write.call_args_list)

    bridge.rx_packets = 2
    bridge.tx_and_publish()
    assert bridge.pub_robot_state.publish.call_count == 2


def diagnostic_packet():
    # status1=1, enable requested/brake/seen, CAN age=3ms.
    # status2=0xD, enable requested/brake/seen, CAN age=1200ms.
    motor1 = 1 | (1 << 4) | (1 << 5) | (1 << 6) | (3 << 8)
    motor2 = 0xD | (1 << 4) | (1 << 5) | (1 << 6) | (1200 << 8)
    flags = ord('J') | (1 << 8) | (1 << 9)
    return struct.pack('<8f', 12345.0, flags, 3.199, -2.6409,
                       1.7, -0.12, motor1, motor2)


def test_board_diagnostic_fields_and_can_freshness():
    diagnostic = serial_interface.decode_board_diagnostics(diagnostic_packet())
    assert diagnostic['mode'] == 'J'
    assert diagnostic['running'] and diagnostic['relay_pin']
    assert diagnostic['targets'] == pytest.approx((3.199, -2.6409))
    assert diagnostic['torques'] == pytest.approx((1.7, -0.12))
    assert diagnostic['motors'][0] == {
        'status': 1, 'enable_requested': True, 'brake_pin': True,
        'can_seen': True, 'locked': False, 'can_age_ms': 3,
    }
    assert diagnostic['motors'][1]['status'] == 0xD
    assert diagnostic['motors'][1]['can_age_ms'] == 1200


def test_diagnostic_reply_is_not_published_as_joint_positions():
    bridge = make_bridge()
    bridge.pending_request = b'D'
    bridge.handle_response(diagnostic_packet())
    assert bridge.last_board_diagnostic['mode'] == 'J'
    assert bridge.pending_request is None
    assert bridge.last_state is None
    applied = bridge.pub_board_target.publish.call_args.args[0]
    assert (applied.q1des, applied.q2des) == pytest.approx((3.199, -2.6409))
    assert bridge.rx_packets == 0
    bridge.ser = Mock()
    bridge.tx_and_publish()
    bridge.pub_robot_state.publish.assert_not_called()


def test_delayed_diagnostic_is_not_mistaken_for_state():
    bridge = make_bridge()
    bridge.pending_request = b'R'
    bridge.handle_response(diagnostic_packet())
    assert bridge.last_state is None
    assert bridge.rx_packets == 0
    assert bridge.pending_request is None


def test_old_firmware_disables_diagnostics_and_continues_state_polling():
    bridge = make_bridge()
    bridge.pending_request = b'D'
    # Older firmware treats D as an ordinary R and returns positions.
    bridge.handle_response(STATE_SAMPLE)
    assert not bridge.board_diagnostics
    assert bridge.last_state is None
    assert bridge.pending_request is None
    bridge.ser = Mock()
    bridge.next_diagnostic_time = 0
    bridge.rx_packets = 1
    bridge.tx_and_publish()
    bridge.ser.write.assert_called_once_with(b'R')
    bridge.handle_response(STATE_SAMPLE)
    assert bridge.last_state == bridge.parse_packet(STATE_SAMPLE)


def test_no_second_request_until_full_response():
    bridge = make_bridge()
    bridge.ser = Mock()
    bridge.rx_packets = 1
    bridge.next_diagnostic_time = 0
    bridge.tx_and_publish()
    bridge.tx_and_publish()
    bridge.ser.write.assert_called_once_with(b'D')
    bridge.handle_response(diagnostic_packet())
    bridge.tx_and_publish()
    assert [call.args[0] for call in bridge.ser.write.call_args_list] == [b'D', b'R']


def test_joint_command_can_request_board_diagnostics():
    bridge = make_bridge()
    bridge.listener_callback(SimpleNamespace(
        xdes=0.0, ydes=0.0, q1des=3.199, q2des=-2.6409))
    packet = bridge.build_packet(b'D')
    assert len(packet) == 34
    assert packet[:1] == b'J' and packet[-1:] == b'D'
    assert struct.unpack('<8f', packet[1:33])[4:6] == pytest.approx((3.199, -2.6409))


def test_lost_reply_retries_same_request_without_changing_response_type(monkeypatch):
    bridge = make_bridge()
    bridge.ser = Mock()
    monkeypatch.setattr(serial_interface.time, 'monotonic', lambda: 1.0)
    bridge.tx_and_publish()
    assert bridge.pending_request == b'R'
    bridge.next_diagnostic_time = 0
    monkeypatch.setattr(serial_interface.time, 'monotonic', lambda: 1.6)
    bridge.tx_and_publish()
    assert [call.args[0] for call in bridge.ser.write.call_args_list] == [b'R', b'R']
    bridge.handle_response(STATE_SAMPLE)
    bridge.tx_and_publish()
    assert bridge.ser.write.call_args.args == (b'D',)


def test_stopped_board_remains_observable_before_first_state():
    bridge = make_bridge()
    bridge.ser = Mock()
    bridge.next_diagnostic_time = 0
    bridge.tx_and_publish()
    bridge.ser.write.assert_called_once_with(b'D')
    stopped = struct.pack('<8f', 12345, ord('C'), 0, 0, 0, 0, 65535 << 8, 65535 << 8)
    bridge.handle_response(stopped)
    bridge.tx_and_publish()
    assert [call.args[0] for call in bridge.ser.write.call_args_list] == [b'D', b'D']
    bridge.handle_response(diagnostic_packet())  # board is now running
    bridge.tx_and_publish()
    assert bridge.ser.write.call_args.args == (b'R',)
    bridge.pub_robot_state.publish.assert_not_called()


@pytest.mark.parametrize('packet', [
    STATE_SAMPLE, diagnostic_packet()[:-1],
    struct.pack('<8f', 12345, ord('X'), 0, 0, 0, 0, 0, 0),
    struct.pack('<8f', 12345, ord('J'), 0, 0, float('nan'), 0, 0, 0),
    struct.pack('<8f', 12345, ord('J'), 0, 0, 0, 0, -1, 0),
    struct.pack('<8f', 12345, ord('J'), 0, 0, 0, 0, 1.5, 0),
])
def test_reject_invalid_diagnostic_records(packet):
    assert serial_interface.decode_board_diagnostics(packet) is None


def test_implausible_state_frame_is_rejected_and_requests_resync():
    bridge = make_bridge()
    assert bridge.parse_packet(STATE_SAMPLE) is not None
    for drop in (1, 2, 3, 5, 7):
        stream = (STATE_SAMPLE * 3)[drop:drop + 32]
        values = bridge.parse_packet(stream)
        if values is not None:
            assert max(abs(values[4]), abs(values[5])) <= 4 * 3.1416
    garbage = struct.pack('<8f', 0, 0, 0, 0, 2.2e23, 0.5, 0, 0)
    bridge.resync_needed = False
    assert bridge.parse_packet(garbage) is None
    assert bridge.resync_needed


def test_rx_realigns_after_an_implausible_frame(monkeypatch):
    monkeypatch.setattr(serial_interface.rclpy, 'ok', lambda: True)
    bridge = make_bridge()
    bridge.pending_request = b'R'
    garbage = struct.pack('<8f', 0, 0, 0, 0, 2.2e23, 0.5, 0, 0)
    chunks = deque([garbage + STATE_SAMPLE[:9]])
    flushed = []

    class FakeSerial:
        @property
        def in_waiting(self):
            return len(chunks[0]) if chunks else 0

        def read(self, count):
            if not chunks:
                bridge.stop_event.set()
                return b''
            return chunks.popleft()

        def reset_input_buffer(self):
            flushed.append(True)

    bridge.ser = FakeSerial()
    bridge.rx_loop()
    assert flushed and bridge.last_state is None


def test_stopped_board_drops_the_last_target():
    bridge = make_bridge()
    bridge.ser = Mock()
    bridge.listener_callback(SimpleNamespace(xdes=0.0, ydes=0.0, q1des=1.0, q2des=1.0))
    assert bridge.command_received
    bridge.last_board_diagnostic = {'running': False}
    bridge.next_diagnostic_time = 0.0
    bridge.tx_and_publish()
    assert not bridge.command_received
    assert bridge.ser.write.call_args[0][0] == b'D'


def test_command_rate_timer_follows_the_parameter():
    bridge = make_bridge()
    assert bridge.set_command_rate(5.0) == 5.0 and bridge.command_timer is None
    assert bridge.set_command_rate(20.0) == 20.0 and bridge.command_timer == ('timer', 0.05)
    assert bridge.set_command_rate(50.0) == 20.0 and bridge.command_timer == ('timer', 0.05)
    bridge.destroy_timer.assert_called()
    assert bridge.set_command_rate(0.0) == 0.0 and bridge.command_timer is None


def test_command_rate_parameter_respects_the_cap():
    bridge = make_bridge()
    bridge.max_command_rate = 100.0
    ok = bridge.on_parameters([SimpleNamespace(name='command_rate', value=50.0)])
    assert ok.successful and bridge.command_rate == 50.0
    too_fast = bridge.on_parameters([SimpleNamespace(name='command_rate', value=500.0)])
    assert not too_fast.successful and bridge.command_rate == 50.0
    assert not bridge.on_parameters([SimpleNamespace(name='command_rate', value=-1.0)]).successful
    assert not bridge.on_parameters([SimpleNamespace(name='max_command_rate', value=500.0)]).successful


def test_sent_commands_are_counted_and_reported():
    bridge = make_bridge()
    bridge.ser = Mock(out_waiting=12)
    bridge.listener_callback(SimpleNamespace(xdes=0.0, ydes=0.0, q1des=0.1, q2des=1.5))
    bridge.set_command_rate(50.0)
    bridge.max_command_rate = 50.0
    bridge.set_command_rate(50.0)
    bridge.last_command_time = 0.0
    bridge.tx_command_only()
    bridge.tx_command_only()
    assert bridge.tx_commands == 1
    bridge.last_command_time = 0.0
    bridge.tx_command_only()
    assert bridge.tx_commands == 2
    data = bridge.pub_serial_stats.publish.call_args if bridge.pub_serial_stats.publish.called else None
    assert data is None
    bridge.publish_serial_stats()
    msg = bridge.pub_serial_stats.publish.call_args.args[0]
    assert msg.data[1] == 12.0 and msg.data[3] == 50.0 and msg.data[0] > 0
    assert bridge.tx_queue_max == 0


def test_main_timer_only_requests_state_while_the_command_timer_runs():
    bridge = make_bridge()
    bridge.ser = Mock(out_waiting=0)
    bridge.listener_callback(SimpleNamespace(xdes=0.0, ydes=0.0, q1des=0.1, q2des=1.5))
    bridge.next_diagnostic_time = float('inf')
    bridge.tx_and_publish()
    assert bridge.ser.write.call_args.args[0][:1] == b'J'
    bridge.set_command_rate(20.0)
    bridge.pending_request = None
    bridge.tx_and_publish()
    assert bridge.ser.write.call_args.args[0] == b'R'


def test_state_rate_parameter_recreates_the_request_timer():
    bridge = make_bridge()
    bridge.command_rate = 50.0
    bridge.max_command_rate = 50.0
    assert bridge.on_parameters([SimpleNamespace(name='state_rate', value=25.0)]).successful
    assert bridge.timer == ('timer', 0.04) and bridge.command_timer == ('timer', 0.02)
    assert bridge.on_parameters([SimpleNamespace(name='state_rate', value=50.0)]).successful
    assert bridge.timer == ('timer', 0.02) and bridge.command_timer is None
    assert not bridge.on_parameters([SimpleNamespace(name='state_rate', value=500.0)]).successful
    assert not bridge.on_parameters([SimpleNamespace(name='state_rate', value=0.0)]).successful


def test_publish_on_receive_sends_the_state_at_once():
    bridge = make_bridge()
    bridge.pending_request = b'R'
    bridge.pending_request_time = 0.0
    bridge.handle_response(STATE_SAMPLE)
    bridge.pub_robot_state.publish.assert_not_called()
    assert len(bridge.rtts) == 1
    bridge.publish_on_receive = True
    bridge.pending_request = b'R'
    bridge.handle_response(STATE_SAMPLE)
    bridge.pub_robot_state.publish.assert_called_once()
    assert bridge.duplicates == 1
    bridge.ser = Mock()
    bridge.tx_and_publish()
    bridge.pub_robot_state.publish.assert_called_once()


def test_commands_continue_while_a_reply_is_missing():
    bridge = make_bridge()
    bridge.ser = Mock(out_waiting=0)
    bridge.listener_callback(SimpleNamespace(xdes=0.0, ydes=0.0, q1des=0.1, q2des=1.5))
    bridge.next_diagnostic_time = float('inf')
    bridge.tx_and_publish()
    assert bridge.pending_request == b'R'
    bridge.ser.write.reset_mock()
    bridge.pending_request_time = serial_interface.time.monotonic()
    bridge.tx_and_publish()
    sent = bridge.ser.write.call_args.args[0]
    assert sent[:1] == b'J' and len(sent) == 33


def test_diagnostic_reply_publishes_torques_and_rate_is_settable():
    bridge = make_bridge()
    bridge.pending_request = b'D'
    bridge.handle_response(diagnostic_packet())
    data = bridge.pub_board.publish.call_args.args[0].data
    assert len(data) == 7 and data[0] == pytest.approx(3.199)
    assert bridge.on_parameters([SimpleNamespace(name='diagnostic_rate', value=10.0)]).successful
    assert bridge.diagnostic_period == pytest.approx(0.1)
    assert not bridge.on_parameters([SimpleNamespace(name='diagnostic_rate', value=100.0)]).successful
