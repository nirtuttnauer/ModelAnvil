"""Refuse and write down every connection outside this computer, in this Python process and every one it starts.

Python imports a module of this name by itself when its folder is on PYTHONPATH, before any other code runs, and child
processes inherit PYTHONPATH. ``MODELANVIL_OUTSIDE_LOG`` names the file that collects one JSON line per attempt.

What it cannot see is written down as well: programs that are not Python, and Python started so that it ignores
PYTHONPATH. ``scripts/local_only_build.py`` reads the file.
"""
import ipaddress
import json
import os
import sys

LOG = os.environ.get('MODELANVIL_OUTSIDE_LOG')
FOLDER = os.path.dirname(os.path.abspath(__file__))


def write(**line):
    with open(LOG, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps({'pid': os.getpid(), 'program': ' '.join(sys.argv[:3])[:200], **line}) + '\n')


def inside(host):
    if host is None:
        return True
    host = host.decode('ascii', 'replace') if isinstance(host, (bytes, bytearray)) else str(host)
    if host in ('', 'localhost'):
        return True
    try:
        address = ipaddress.ip_address(host.split('%')[0])
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def refuse(event, host, port=None):
    if not inside(host):
        address = f'{host}:{port}' if port else str(host)
        write(kind='outside', event=event, address=address)
        raise PermissionError(f'Refused a connection outside this computer: {address}')


def started(command, env):
    """A child process: watched when it is a Python that will load this file, otherwise noted by name."""
    command = [os.fsdecode(part) for part in ([command] if isinstance(command, (str, bytes)) else command or [])]
    name = os.path.basename(command[0]) if command else ''
    folders = (os.environ if env is None else env).get('PYTHONPATH') or ''
    ignores = any(part.startswith('-') and not part.startswith('--') and set(part) & set('IES') for part in command[1:4])
    if not (name.lower().startswith('python') and not ignores and FOLDER in str(folders).split(os.pathsep)):
        write(kind='unwatched', command=' '.join(command)[:300])


def watch(event, args):
    if event in ('socket.connect', 'socket.sendto', 'socket.sendmsg'):
        address = args[1]
        if isinstance(address, tuple):  # a path or None is a socket file or a connected socket
            refuse(event, address[0], address[1] if len(address) > 1 else None)
    elif event in ('socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'):
        refuse(event, args[0], args[1] if event == 'socket.getaddrinfo' and len(args) > 1 else None)
    elif event == 'subprocess.Popen':
        started(args[1], args[3])
    elif event in ('os.exec', 'os.posix_spawn'):
        started(args[1], args[2])
    elif event == 'os.system':
        write(kind='unwatched', command=os.fsdecode(args[0])[:300])


if LOG:
    write(kind='watching')
    sys.addaudithook(watch)
