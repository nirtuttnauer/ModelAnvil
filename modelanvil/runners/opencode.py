"""Models through the OpenCode program installed on this computer, on its owner's own sign-in.

ModelAnvil never reads OpenCode's credentials: it starts the unmodified program for each question, with every tool
denied, and reads the answer it prints. That also reaches the free models, which only OpenCode itself may call.
Available where ``MODELANVIL_OPENCODE`` allows it (the desktop app by default, because everyone using a shared server
would otherwise spend its owner's account), and only for models the project ticks in its privacy settings.
"""
from contextlib import contextmanager
from functools import lru_cache
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time

from django.conf import settings

from modelanvil.runners import model_terms

log = logging.getLogger(__name__)
#: An app started from the desktop has none of the places OpenCode installs to on its PATH.
_PLACES = ('~/.opencode/bin', '~/.local/bin', '/opt/homebrew/bin', '/usr/local/bin', '~/.npm-global/bin', '~/.volta/bin', '~/.bun/bin')
#: Model families worth offering out of the hundreds OpenCode sells. A name says nothing about terms: those are in model_terms.py.
_FAMILIES = re.compile(r'^(deepseek|qwen|kimi|glm|minimax|mimo|hy\d|nemotron|mistral|ministral|devstral|longcat|step|gpt-oss|gemma|llama)')
#: The name shown for it, in place of its web address.
PROVIDER = 'OpenCode'
#: Stands where a hosted provider has its address.
ENDPOINT = 'opencode'
#: Models that think at length unless told otherwise. OpenCode 2 lists no details, so the ones checked by hand stand here.
_LESS_THINKING = {'deepseek-v4.1-flash': 'low', 'deepseek-v4.1-flash-free': 'low'}
LIST_SECONDS = 600
RETRY_LIST_SECONDS = 60
ANSWER_SECONDS = 180
MOST_MODELS = 64


class Listing:
    """A list worth keeping for ten minutes. The first reader waits for it; later ones refresh it behind the scenes.

    ``read`` returns the list, or None when it could not be read: then the last one stays, and is read again soon.
    """

    def __init__(self, read, name):
        self.read, self.name, self.lock = read, name, threading.Lock()
        self.clear()

    def clear(self):
        self.at, self.found, self.refreshing = None, [], False

    def refresh(self):
        found = None
        try:
            found = self.read()
        finally:
            with self.lock:
                self.refreshing = False
                if found is not None:
                    self.found = found
                self.at = time.monotonic() - (0 if found else LIST_SECONDS - RETRY_LIST_SECONDS)

    def get(self):
        with self.lock:
            first = self.at is None
            start = (first or time.monotonic() - self.at > LIST_SECONDS) and not self.refreshing
            if start:
                self.refreshing = True
        if start and first:
            self.refresh()
        elif start:
            threading.Thread(target=self.refresh, name=self.name, daemon=True).start()
        elif first:
            deadline = time.monotonic() + 35
            while self.at is None and time.monotonic() < deadline:
                time.sleep(0.05)
        return list(self.found)


def enabled():
    return bool(settings.MODELANVIL_OPENCODE) and not settings.MODELANVIL_OFFLINE


def _path():
    return os.pathsep.join([os.environ.get('PATH', ''), *(os.path.expanduser(place) for place in _PLACES)])


def _environment(version, folder, config=None):
    # The program gets this computer's ordinary environment, without the server's own settings and secrets.
    kept = {k: v for k, v in os.environ.items() if not k.startswith(('MODELANVIL_', 'DJANGO_', 'DATABASE_', 'OPENCODE_CONFIG'))}
    # OpenCode 1 keeps no history this way. OpenCode 2 would lose the sign-in too, so there each session is deleted afterwards.
    history = {'OPENCODE_DB': ':memory:'} if version == 1 else {}
    # The person's own instructions (~/.claude/CLAUDE.md, OpenCode's AGENTS.md), plugins and connected servers stay out of
    # every question: the model would be sent them, and they would colour its answers. The sign-in is kept elsewhere.
    return {**kept, 'PATH': _path(), 'OPENCODE_DISABLE_PROJECT_CONFIG': '1', 'OPENCODE_DISABLE_AUTOUPDATE': '1',
            'OPENCODE_DISABLE_CLAUDE_CODE': '1', 'XDG_CONFIG_HOME': os.path.join(folder, 'config'), 'OPENCODE_TEST_HOME': folder,
            **history, **({'OPENCODE_CONFIG_CONTENT': config} if config else {})}


def _run(executable, version, *arguments):
    """What a short command printed, or None when it failed."""
    try:
        with tempfile.TemporaryDirectory(prefix='modelanvil-opencode-', ignore_cleanup_errors=True) as folder:
            done = subprocess.run([executable, *arguments], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
                                  stdin=subprocess.DEVNULL, cwd=folder, env=_environment(version, folder))
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


@lru_cache(maxsize=4)
def _version_of(executable, changed):
    said = re.search(r'(\d+)\.\d+\.\d+', _run(executable, 1, '--version') or '')
    return int(said[1]) if said else 2


def _program():
    """The installed program and its major version: 1 and 2 take different options. ``(None, 0)`` when there is none."""
    executable = shutil.which('opencode', path=_path())
    return (executable, _version_of(executable, os.stat(executable).st_mtime_ns)) if executable else (None, 0)


def is_offered(name):
    """Whether a paid model belongs on the list. It may still be one whose terms nobody has read, and is then shown as unknown."""
    return name in model_terms.REVIEWED or bool(_FAMILIES.match(name))


def _offered(model, name, *, free, variant):
    plan = ' Go' if model.startswith('opencode-go/') else ''
    return {'id': model, 'name': f'{name} (OpenCode{plan})', 'free': free, 'variant': variant}


def _ordered(found):
    # The person's paid models first, then the free ones; by name within each.
    return sorted(found, key=lambda m: (m['free'], m['name'].lower()))[:MOST_MODELS]


def _is_free(name):
    return name.endswith('-free') or name == 'big-pickle'


def parse_ids(text):
    """OpenCode 2's ``opencode models`` prints only ids, one a line."""
    found = []
    for provider, name in re.findall(r'^\s*(opencode[\w.-]*)/([\w.:-]+)\s*$', text, re.M):
        if _is_free(name) or is_offered(name):
            found.append(_offered(f'{provider}/{name}', name, free=_is_free(name), variant=_LESS_THINKING.get(name, '')))
    return _ordered(found)


def parse_models(text):
    """OpenCode 1's ``opencode models --verbose`` prints each model's id on a line, then its details as JSON."""
    decoder, found = json.JSONDecoder(), []
    for match in re.finditer(r'^([\w.-]+/\S+)\n(?=\{)', text, re.M):
        try:
            details, _ = decoder.raw_decode(text, match.end())
        except ValueError:
            continue
        provider, name = match[1].split('/', 1)
        cost = details.get('cost') or {}
        free = cost.get('input') == 0 and cost.get('output') == 0 and _is_free(name)
        output = (details.get('capabilities') or {}).get('output') or {}
        if not provider.startswith('opencode') or not (free or is_offered(name)) or output.get('text') is False or details.get('status') == 'deprecated':
            continue
        # Thinking costs time and money that short answers don't need.
        variant = next((v for v in ('none', 'minimal', 'low') if v in (details.get('variants') or {})), '')
        found.append(_offered(match[1], str(details.get('name') or name)[:120], free=free, variant=variant))
    return _ordered(found)


def _read_list():
    executable, version = _program()
    if not executable:
        return []
    said = _run(executable, version, 'models', '--verbose') if version == 1 else _run(executable, version, 'models')
    if said is None:
        log.warning('OpenCode %s is installed but did not list its models', version)
        return None
    return parse_models(said) if version == 1 else parse_ids(said)


_listed = Listing(lambda: _read_list(), 'opencode-models')


def models():
    """The models the installed OpenCode has for its owner that a build may be offered."""
    return _listed.get() if enabled() else []


def _question(messages):
    """OpenCode takes one system prompt and one message, so an earlier exchange is written out above the last question."""
    system = '\n\n'.join(m['content'] for m in messages if m['role'] == 'system')
    turns = [m for m in messages if m['role'] != 'system']
    if len(turns) == 1:
        return system, turns[0]['content']
    said = '\n\n'.join(f"{'Assistant' if m['role'] == 'assistant' else 'User'}: {m['content']}" for m in turns)
    return system, f'The conversation so far:\n\n{said}\n\nWrite only the next reply of the assistant.'


def _config(system, temperature):
    value = json.dumps({'share': 'disabled', 'autoupdate': False, 'snapshot': False, 'permission': {'*': 'deny'},
        'agent': {'modelanvil': {'mode': 'primary', 'description': 'Answers one question', 'temperature': temperature,
                                 'prompt': system or 'Answer the message.', 'permission': {'*': 'deny'}}}})
    # OpenCode fills in {file:...} and {env:...} anywhere in its configuration; a prompt must never read this computer.
    return re.sub(r'\{(?=\s*(?:file|env)\s*:)', r'\\u007b', value, flags=re.I)


def _stop(process):
    if process.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (OSError, ProcessLookupError):
        pass


def _reason(row):
    error = row.get('error') or {}
    said = str((error.get('data') or {}).get('message') or error.get('message') or error.get('name') or 'no reason given') if isinstance(error, dict) else str(error)
    return re.sub(r'\b[\w-]*(?:sk|key|token)[-_][\w-]{8,}', '[hidden]', said, flags=re.I)[:300]


@contextmanager
def session(value, messages, *, temperature):
    """The same parts as a connected provider's stream; the answer arrives whole."""
    executable, version = _program() if enabled() else (None, 0)
    if not executable:
        raise ValueError('External generation failed: OpenCode is not installed on this computer.')
    system, text = _question(messages)
    model = value['model']
    variant = next((m['variant'] for m in models() if m['id'] == model), '')
    seen = {}
    with tempfile.TemporaryDirectory(prefix='modelanvil-chat-', ignore_cleanup_errors=True) as folder:
        command = [executable, 'run', '--format', 'json', '--agent', 'modelanvil', '--title', 'ModelAnvil']
        if version == 1:
            command += ['--pure', '--dir', folder, '--model', model, *(['--variant', variant] if variant else [])]
        else:
            # On its own rather than through the person's background service, which would not get this configuration.
            command += ['--standalone', '--archived', '--model', f'{model}#{variant}' if variant else model]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                   encoding='utf-8', errors='replace', cwd=folder, env={**_environment(version, folder, _config(system, temperature)), 'PWD': folder},
                                   start_new_session=os.name == 'posix')
        started = time.monotonic()  # before the timer, so an answer it stops always counts as too long
        timer = threading.Timer(ANSWER_SECONDS, _stop, [process])
        timer.start()
        try:
            yield _parts(process, text, model, seen, started)
        finally:
            timer.cancel()
            _stop(process)
            process.wait()
            process.stdout.close()
            if version != 1 and re.fullmatch(r'ses_\w+', seen.get('session') or ''):
                # Only the session this question made. Not waited for: it takes a second or two.
                threading.Thread(target=_run, args=(executable, version, '--standalone', 'session', 'delete', seen['session']),
                                 name='opencode-forget').start()


def _parts(process, text, model, seen, started):
    try:
        process.stdin.write(text)
        process.stdin.close()
    except OSError:
        pass  # it ended already, and what it printed says why
    said, finish, usage, failure = 0, None, {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}, ''
    for line in process.stdout:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        seen['session'] = row.get('sessionID') or seen.get('session')
        part = row.get('part') or {}
        if row.get('type') == 'text' and part.get('text'):
            said += len(part['text'])
            if said > 32000:
                raise ValueError('External output exceeds the text limit.')
            yield {'text': part['text']}
        elif row.get('type') == 'step_finish':
            finish = 'length' if part.get('reason') == 'length' else 'stop'
            tokens = part.get('tokens') or {}
            cache = tokens.get('cache') or {}
            usage['prompt_tokens'] += sum(int(n or 0) for n in (tokens.get('input'), cache.get('read'), cache.get('write')))
            usage['completion_tokens'] += sum(int(tokens.get(k) or 0) for k in ('output', 'reasoning'))
            usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
        elif row.get('type') == 'error':
            failure = _reason(row)
    if finish is None and said and process.wait() == 0:
        finish = 'stop'
    if failure or finish is None:
        if not failure and time.monotonic() - started >= ANSWER_SECONDS:
            failure = 'the model took too long to answer'
        raise ValueError(f"External generation failed: OpenCode could not answer ({failure or 'it stopped without an answer'}).")
    yield {'finish_reason': finish, 'usage': usage, 'elapsed_seconds': time.monotonic() - started, 'provider_model': model}
