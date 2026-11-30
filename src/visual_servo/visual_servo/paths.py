import os


def repo_root():
    here = os.path.dirname(os.path.realpath(__file__))
    while True:
        if os.path.isdir(os.path.join(here, '.git')):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            return None
        here = parent


def data_dir(*parts):
    root = os.environ.get('RP_DATA_DIR')
    if not root:
        repo = repo_root()
        root = os.path.join(repo, 'data') if repo else os.path.expanduser('~/rp_data')
    return os.path.join(os.path.expanduser(root), *parts)
