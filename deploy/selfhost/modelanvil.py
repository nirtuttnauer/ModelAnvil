#!/usr/bin/env python3
"""Standard-library installer/controller for a verified, provisioned local Docker release."""
import argparse
import base64
from contextlib import contextmanager
import getpass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import webbrowser

FILES={'modelanvil.py','compose.yaml','reference.json','README.md','LICENSE','requirements.selfhost.lock.txt','images.tar'}
BACKED_UP=('database.dump','artifacts.tar','.env','instance.json')
MINIMUM_PASSWORD=10
# Secrets that not every installation has. A key change (change-key) adds them; OLD ones are there only while it runs.
SEEDS=('MODELANVIL_PASSPORT_SIGNING_KEY','MODELANVIL_OLD_PASSPORT_SIGNING_KEY','MODELANVIL_CHECKPOINT_SIGNING_KEY')
OPTIONAL={**dict.fromkeys(('MODELANVIL_SECRETS_KEY','MODELANVIL_OLD_SECRETS_KEYS'),r'[A-Za-z0-9_-]{32,128}'),**dict.fromkeys(SEEDS,r'[A-Za-z0-9+/]{43}=')}
# Runs inside the release's own API image, without a network, because this controller has only Python's standard
# library. Every release image since 0.1.0 has the `cryptography` package. The first line of the input holds the
# password, so it never shows in a process list, an environment or a file. AES-256-GCM in 1 MiB blocks; the key comes
# from the password and a random salt per file (scrypt). A block's nonce holds its number and whether it is the last,
# and the backup's ID and the file's name are authenticated with it: nothing can be changed, cut off or swapped.
SEALER=r'''
import json,os,sys
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
source,out=sys.stdin.buffer,sys.stdout.buffer
MAGIC,BLOCK=b'MASEALED1',1024*1024
ask=json.loads(source.readline())
seal=ask['action']=='seal'
if seal:
    salt=os.urandom(16);out.write(MAGIC+salt)
else:
    header=source.read(len(MAGIC)+16);salt=header[len(MAGIC):]
    if not header.startswith(MAGIC) or len(salt)!=16:sys.exit(3)
box=AESGCM(Scrypt(salt=salt,length=32,n=2**17,r=8,p=1).derive(ask['password'].encode()))
size=BLOCK if seal else BLOCK+16
number,block=0,source.read(size)
while True:
    following=source.read(size)
    nonce=number.to_bytes(11,'big')+(b'\0' if following else b'\1')
    try:out.write((box.encrypt if seal else box.decrypt)(nonce,block,ask['purpose'].encode()))
    except InvalidTag:sys.exit(3)
    if not following:break
    number,block=number+1,following
out.flush()
'''


class InstallError(ValueError):pass
class CannotOpen(InstallError):pass


def new_password(from_stdin):
    if from_stdin:value=sys.stdin.readline().rstrip('\r\n')
    else:
        value=getpass.getpass(f'New backup password ({MINIMUM_PASSWORD}+ characters): ')
        if getpass.getpass('The same password again: ')!=value:raise InstallError('The two passwords differ. Nothing was changed.')
    if len(value)<MINIMUM_PASSWORD:raise InstallError(f'Use a backup password of at least {MINIMUM_PASSWORD} characters. Nothing was changed.')
    return value


def derived_seed(secret,salt,info):
    """The signing key that the API makes from its main secret (HKDF-SHA256, 32 bytes) while it has no key of its own."""
    return base64.b64encode(hmac.digest(hmac.digest(salt,secret.encode(),'sha256'),info+b'\x01','sha256')).decode()


def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            block=stream.read(4*1024**2)
            if not block:break
            value.update(block)
    return value.hexdigest()


def read_json(path,maximum=65536):
    with path.open('rb') as stream:raw=stream.read(maximum+1)
    if len(raw)>maximum:raise InstallError('Configuration exceeds its supported size.')
    value=json.loads(raw)
    if not isinstance(value,dict):raise InstallError('Configuration requires a JSON object.')
    return value


def write_json(path,value):
    temporary=path.with_name(path.name+'.tmp')
    with open(temporary,'w',opener=lambda p,flags:os.open(p,flags,0o600)) as stream:json.dump(value,stream,indent=2)
    os.replace(temporary,path)


def release(directory):
    if any(p.name not in FILES|{'release.json','.DS_Store'} for p in directory.iterdir()):raise InstallError('Release contains unlisted files or directories.')
    value=read_json(directory/'release.json')
    if (value.get('schema_version')!='modelanvil.selfhost-release.v1' or not isinstance(value.get('files'),dict)
            or set(value['files'])!=FILES or set(value.get('images',{}))!={'api','web','db'}
            or not re.fullmatch(r'[a-z0-9][a-z0-9.-]{0,79}',value.get('version',''))
            or any(not re.fullmatch(r'sha256:[a-f0-9]{64}',v) for v in value['images'].values())):
        raise InstallError('This directory is not a complete self-host release.')
    for name,pin in value['files'].items():
        if not isinstance(pin,dict) or type(pin.get('bytes')) is not int or not 0<pin['bytes']<=4*1024**3 or not re.fullmatch(r'[a-f0-9]{64}',pin.get('sha256','')):raise InstallError('Release file manifest is invalid.')
        path=directory/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=pin['bytes'] or sha(path)!=pin['sha256']:
            raise InstallError('Release checksum failed: '+name)
    return value


class Instance:
    def __init__(self,root):
        self.root=root.resolve();self.temporary=tempfile.TemporaryDirectory(prefix='modelanvil-controller-')
        clean={'PATH':os.environ.get('PATH',''),'HOME':str(Path.home())}
        try:
            result=subprocess.run(['docker','context','inspect','--format','{{json .Endpoints.docker.Host}}'],env=clean,capture_output=True,timeout=5,check=True)
            endpoint=json.loads(result.stdout)
            if not isinstance(endpoint,str) or not endpoint.startswith('unix:///') or not stat.S_ISSOCK(os.stat(endpoint[7:]).st_mode):raise ValueError()
        except (OSError,ValueError,subprocess.SubprocessError):raise InstallError('Start the local Unix-socket Docker engine with Compose v2, then retry.') from None
        self.docker=['docker','--host',endpoint];self.env={**clean,'DOCKER_CONFIG':self.temporary.name}
        # Compose can be installed under the user's Docker config. Expose only that installed binary, never registry credentials.
        plugins=subprocess.run([*self.docker,'info','--format','{{json .ClientInfo.Plugins}}'],env=clean,capture_output=True,timeout=5,check=True)
        compose=next((Path(v['Path']).resolve() for v in json.loads(plugins.stdout) if v.get('Name')=='compose'),None)
        if compose is None or not compose.is_absolute() or not compose.is_file() or not os.access(compose,os.X_OK):raise InstallError('Install Docker Compose v2 or later, then retry.')
        directory=Path(self.temporary.name)/'cli-plugins';directory.mkdir(mode=0o700);(directory/'docker-compose').symlink_to(compose)
        version=self.call(['compose','version','--short'],timeout=5).decode().strip()
        match=re.match(r'^v?(\d+)\.',version)
        if not match or int(match[1])<2:raise InstallError('Docker Compose v2 or later is required.')
        info=json.loads(self.call(['info','--format','{{json .}}']))
        if info.get('OSType')!='linux' or type(info.get('MemTotal')) is not int or info['MemTotal']<4*1024**3:raise InstallError('The CPU self-host package requires a local Linux Docker engine with at least4GiB assigned memory.')
        self.architecture={'aarch64':'arm64','x86_64':'amd64'}.get(info.get('Architecture'),info.get('Architecture'))
        if self.architecture!='arm64':raise InstallError('This package requires a native Linux arm64 Docker engine; emulation and other architectures need separate qualification.')
        self.state=read_json(self.root/'instance.json') if (self.root/'instance.json').exists() else None

    def call(self,args,*,data=None,input_file=None,output=None,timeout=240):
        with tempfile.TemporaryFile() as diagnostic:
            try:
                result=subprocess.run([*self.docker,*args],input=data,stdin=input_file,stdout=output or subprocess.PIPE,stderr=diagnostic,env=self.env,timeout=timeout)
                if result.returncode:
                    if self.root.is_dir():
                        diagnostic.seek(0);raw=diagnostic.read(1024*1024)
                        with open(self.root/'controller-private.log','ab',opener=lambda p,flags:os.open(p,flags,0o600)) as stream:
                            stream.write(('Operation: '+args[0]+'\n').encode()+raw+b'\n')
                    raise InstallError('Docker operation failed: '+args[0]+'. Inspect status and the private controller log.')
                return result.stdout
            except subprocess.TimeoutExpired:raise InstallError('Docker operation exceeded its time limit. Inspect status before retrying.') from None

    def compose(self,*args,**kwargs):
        if self.state is None:raise InstallError('Initialize an installation directory first.')
        return self.call(['compose','--env-file',str(self.root/'.env'),'-p',self.state['compose_project'],'-f',str(self.root/'release/compose.yaml'),*args],**kwargs)

    def background(self):
        """The services beside the API in the installed release. Releases before 0.5 have no clean-up service."""
        known=(self.root/'release/compose.yaml').read_text().splitlines()
        return [name for name in ('worker','reconciler','cleanup') if '  '+name+':' in known]

    def environment(self,manifest,*,host,bind,http_port,https_port,secrets_from=None):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]{0,252}',host) or '..' in host:raise InstallError('Use an explicit local/LAN hostname without paths or credentials.')
        try:socket.inet_aton(bind)
        except OSError:raise InstallError('Use an explicit IPv4 bind address.') from None
        if any(type(p) is not int or not 1024<=p<=65535 for p in (http_port,https_port)) or http_port==https_port:
            raise InstallError('Select different HTTP/HTTPS ports from1024–65535.')
        values=secrets_from or {'DJANGO_SECRET_KEY':secrets.token_urlsafe(64),'MODELANVIL_SECRETS_KEY':secrets.token_urlsafe(64),'POSTGRES_PASSWORD':secrets.token_urlsafe(32)}
        entries={**values,'MODELANVIL_DOMAIN':host,'MODELANVIL_BIND_ADDRESS':bind,'MODELANVIL_HTTP_PORT':str(http_port),'MODELANVIL_HTTPS_PORT':str(https_port),
            'MODELANVIL_PUBLIC_ORIGIN':f'https://{host}:{https_port}','MODELANVIL_SELFHOST_WORKER_ID':str(self.state.get('worker_id',0)),
            **{'MODELANVIL_'+key.upper()+'_IMAGE':value for key,value in manifest['images'].items()}}
        # In one step: after a crash the file holds the old secrets or the new ones, never half of either.
        temporary=self.root/'.env.tmp';temporary.unlink(missing_ok=True)
        with open(temporary,'w',opener=lambda p,flags:os.open(p,flags,0o600)) as stream:
            stream.write(''.join(k+'='+v+'\n' for k,v in entries.items()));stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,self.root/'.env')
        self.state.update(origin=entries['MODELANVIL_PUBLIC_ORIGIN'],host=host,bind=bind,http_port=http_port,https_port=https_port,version=manifest['version'])
        write_json(self.root/'instance.json',self.state)

    def load_images(self,manifest,directory=None):
        if manifest.get('architecture')!=self.architecture:raise InstallError('Release and native engine architectures differ; emulation is not qualified.')
        for identifier in manifest['images'].values():
            try:self.call(['image','inspect',identifier],timeout=5)
            except InstallError:
                self.call(['load','--input',str((directory or self.root/'release')/'images.tar')],timeout=600);break
        for identifier in manifest['images'].values():
            info=json.loads(self.call(['image','inspect',identifier],timeout=5))[0]
            if info['Id']!=identifier or info['Architecture']!=manifest['architecture'] or info['Os']!='linux':raise InstallError('Release image identity/platform differs from its manifest.')

    def sealer(self,image,**streams):
        return subprocess.Popen([*self.docker,'run','--rm','-i','--pull','never','--network','none','--read-only','--cap-drop','ALL',
            '--security-opt','no-new-privileges','--memory','512m',image,'python','-c',SEALER],stdin=subprocess.PIPE,env=self.env,**streams)

    @contextmanager
    def sealed_file(self,image,password,purpose,path):
        """A stream whose content lands encrypted in ``path``. The readable content is never written to disk."""
        with open(path,'wb',opener=lambda p,flags:os.open(p,flags|os.O_EXCL,0o600)) as target,tempfile.TemporaryFile() as diagnostic:
            process=self.sealer(image,stdout=target,stderr=diagnostic)
            try:
                process.stdin.write(json.dumps({'action':'seal','password':password,'purpose':purpose}).encode()+b'\n');process.stdin.flush()
                yield process.stdin
                process.stdin.close()
                if process.wait(timeout=3600):raise InstallError('The backup could not be encrypted: '+path.name)
            except (BrokenPipeError,subprocess.TimeoutExpired):raise InstallError('The backup could not be encrypted: '+path.name) from None
            finally:self.end(process)

    @contextmanager
    def opened_file(self,image,password,purpose,path):
        """The readable content of an encrypted file, as a stream. Leaving the block raises if any of it was not as written."""
        with path.open('rb') as source,tempfile.TemporaryFile() as diagnostic:
            process=self.sealer(image,stdout=subprocess.PIPE,stderr=diagnostic)
            def feed():
                try:
                    process.stdin.write(json.dumps({'action':'open','password':password,'purpose':purpose}).encode()+b'\n')
                    shutil.copyfileobj(source,process.stdin,1024**2)
                except (OSError,ValueError):pass  # the exit code says why
                finally:
                    try:process.stdin.close()
                    except OSError:pass
            feeder=threading.Thread(target=feed,daemon=True);feeder.start()
            try:
                yield process.stdout
                # Read what the block left over, so a tail that was changed is noticed too.
                while process.stdout.read(1024**2):pass
                code=process.wait(timeout=60);feeder.join(60)
                if code==3:raise CannotOpen('The password is wrong, or this file was changed: '+path.name)
                if code:raise InstallError('The backup could not be decrypted: '+path.name)
            finally:self.end(process)

    @staticmethod
    def end(process):
        if process.poll() is None:process.kill()
        process.wait()
        for stream in (process.stdin,process.stdout):
            try:
                if stream:stream.close()
            except OSError:pass

    def start(self):
        self.compose('up','-d','--wait','--wait-timeout','120','db','api',*self.background(),'web')
        ca=self.root/'ca.crt'
        for _attempt in range(30):
            try:self.compose('cp','web:/data/caddy/pki/authorities/local/root.crt',str(ca),timeout=5);break
            except InstallError:time.sleep(.5)
        else:raise InstallError('The local TLS authority was not available; inspect deployment readiness.')
        ca.chmod(0o644)
        context=ssl.create_default_context(cafile=str(ca))
        with urllib.request.urlopen(self.state['origin']+'/api/v1/ready/',context=context,timeout=10) as response:
            if response.status!=200:raise InstallError('The installation is not ready.')
        return {'origin':self.state['origin'],'ready':True,'ca':str(ca),'version':self.state['version'],'production_qualified':False}

    def bootstrap(self,credentials):
        self.compose('up','-d','--wait','--wait-timeout','60','db')
        self.compose('run','--rm','-T','migrate')
        raw=self.compose('run','--rm','-T','--no-deps','migrate','python','manage.py','initialize_selfhost',data=json.dumps(credentials).encode())
        result=json.loads(raw);self.state.update({k:result[k] for k in ('tenant','project','worker_id','pool','runner_manifest')})
        return result

    def launchers(self):
        command='exec python3 '+shlex.quote(str(self.root/'release/modelanvil.py'))+' start --directory '+shlex.quote(str(self.root))+' --open\n'
        app=self.root/'ModelAnvil.app/Contents';(app/'MacOS').mkdir(parents=True,exist_ok=True)
        (app/'MacOS/launch').write_text('#!/bin/sh\n'+command);(app/'MacOS/launch').chmod(0o700)
        import plistlib
        with (app/'Info.plist').open('wb') as stream:plistlib.dump({'CFBundleIdentifier':'local.modelanvil.launcher','CFBundleName':'ModelAnvil','CFBundleExecutable':'launch','CFBundlePackageType':'APPL','CFBundleVersion':'1'},stream)
        # The desktop-file format uses quoted arguments, not shell expansion.
        quote=lambda text:'"'+str(text).replace('%','%%').replace('\\','\\\\').replace('"','\\"').replace('`','\\`').replace('$','\\$')+'"'
        (self.root/'ModelAnvil.desktop').write_text('[Desktop Entry]\nType=Application\nName=ModelAnvil\nTerminal=false\nExec=python3 '+quote(self.root/'release/modelanvil.py')+' start --directory '+quote(self.root)+' --open\n')
        (self.root/'ModelAnvil.desktop').chmod(0o700)

    def install(self,source,credentials,options):
        if self.root.exists():raise InstallError('Install into a new directory. Existing instances and user data are never overwritten.')
        manifest=release(source)
        self.root.mkdir(parents=True,mode=0o700);self.root.chmod(0o700);shutil.copytree(source,self.root/'release',ignore=shutil.ignore_patterns('.DS_Store'))
        self.state={'schema_version':'modelanvil.selfhost-instance.v1','compose_project':'modelanvil-local-'+uuid.uuid4().hex[:12]}
        self.environment(manifest,host=options.host,bind=options.bind,http_port=options.http_port,https_port=options.https_port)
        self.load_images(manifest);return self.initialize(credentials)

    def initialize(self,credentials):
        self.bootstrap(credentials);manifest=read_json(self.root/'release/release.json')
        options={k:self.state[k] for k in ('host','bind','http_port','https_port')}
        self.environment(manifest,**options,secrets_from=self.private_secrets(self.root/'.env'))
        self.launchers();return self.start()

    def backup(self,destination,*,restart=True,password=None):
        if destination.exists():raise InstallError('Use a new backup directory so previous recovery points survive.')
        destination.mkdir(parents=True,mode=0o700)
        self.compose('stop','web','api',*self.background())
        completed=False
        try:
            self.compose('run','--rm','-T','--no-deps','migrate','python','-c',
                "import django;django.setup();from modelanvil.jobs.models import Job;assert not Job.all_objects.filter(status__in=['queued','running','interrupted']).exists(),'Wait for or cancel active jobs before backing up.'")
            identifier=uuid.uuid4().hex;ending='.sealed' if password else ''
            image=read_json(self.root/'release/release.json')['images']['api'] if password else None
            def writing(name):
                if password:return self.sealed_file(image,password,identifier+':'+name,destination/(name+ending))
                return open(destination/name,'wb',opener=lambda p,flags:os.open(p,flags,0o600))
            with writing('database.dump') as stream:
                self.compose('exec','-T','db','pg_dump','-U','modelanvil','-d','modelanvil','-Fc',output=stream)
            with writing('artifacts.tar') as stream:
                self.compose('run','--rm','-T','--no-deps','migrate','tar','-C','/app/storage/artifacts','-cf','-','.',output=stream)
            for name in ('.env','instance.json'):
                with writing(name) as stream:stream.write((self.root/name).read_bytes())
            # Older controllers refuse the v2 name instead of misreading an encrypted backup.
            write_json(destination/'backup.json',{'schema_version':'modelanvil.selfhost-backup.v'+('2' if password else '1'),'release':self.state['version'],
                **({'protection':'scrypt-aes256gcm-1','id':identifier} if password else {}),
                'files':{n+ending:sha(destination/(n+ending)) for n in BACKED_UP}})
            completed=True
        finally:
            if restart or not completed:self.start()
        return {'backup':str(destination),'verified_checksums':4,'contains_private_identity_and_credentials':True,'password_protected':bool(password)}

    def container_status(self):
        raw=self.compose('ps','--format','json').decode().strip()
        if not raw:return []
        return json.loads(raw) if raw.startswith('[') else [json.loads(line) for line in raw.splitlines()]

    def private_secrets(self,path):return self.parse_secrets(path.read_text())

    @staticmethod
    def parse_secrets(text):
        values=dict(line.split('=',1) for line in text.splitlines() if '=' in line)
        result={k:values.get(k,'') for k in ('DJANGO_SECRET_KEY','POSTGRES_PASSWORD')}
        if any(not re.fullmatch(r'[A-Za-z0-9_-]{32,128}',v) for v in result.values()):raise InstallError('The private instance secrets are invalid.')
        for name,shape in OPTIONAL.items():
            if values.get(name):
                if not re.fullmatch(shape,values[name]):raise InstallError('The private instance secrets are invalid.')
                result[name]=values[name]
        return result

    def upgrade(self,source,backup,password=None):
        manifest=release(source);self.load_images(manifest,directory=source)
        if manifest['version']==self.state['version']:raise InstallError('This release is already installed.')
        staged=self.root/('.release-staging-'+uuid.uuid4().hex[:8]);shutil.copytree(source,staged);release(staged)
        self.backup(backup,restart=False,password=password)
        previous=self.root/'release-history'/(self.state['version']+'-'+uuid.uuid4().hex[:8]);previous.parent.mkdir(exist_ok=True)
        private=self.private_secrets(self.root/'.env');options={k:self.state[k] for k in ('host','bind','http_port','https_port')}
        shutil.move(str(self.root/'release'),str(previous));shutil.move(str(staged),str(self.root/'release'))
        try:
            self.environment(manifest,**options,secrets_from=private)
            self.compose('run','--rm','-T','migrate');result=self.start()
        except Exception as error:
            reason=str(error) if isinstance(error,InstallError) else type(error).__name__
            progress={'old_release':str(previous)}
            try:self.roll_back(previous,backup,private,options,manifest['version'],progress,password)
            except Exception as second:
                detail=str(second) if isinstance(second,InstallError) else type(second).__name__
                # Name where the releases are now: the rollback may already have moved them.
                raise InstallError(f'Upgrade to {manifest["version"]} failed ({reason}) and the automatic rollback also failed ({detail}). '
                    f'Restore the backup in {backup} with the release now in {progress["old_release"]}'
                    +(f' (the failed release is in {progress["failed_release"]}).' if progress.get('failed_release') else '.')) from None
            raise InstallError(f'Upgrade to {manifest["version"]} failed ({reason}). The previous release {self.state["version"]} and its data were restored and restarted.') from None
        result['previous_release_retained']=str(previous);result['backup']=str(backup)
        return result

    def roll_back(self,previous,backup,private,options,failed_version,progress=None,password=None):
        """Put back the release and database from just before a failed upgrade.

        The paired backup was taken with writes stopped, so restoring it also
        undoes any migrations the new release ran before it failed.
        """
        try:self.compose('stop','web','api',*self.background())
        except InstallError:pass
        failed=self.root/'release-history'/('failed-'+failed_version+'-'+uuid.uuid4().hex[:8])
        progress=progress if progress is not None else {}
        shutil.move(str(self.root/'release'),str(failed));progress['failed_release']=str(failed)
        shutil.move(str(previous),str(self.root/'release'));progress['old_release']=str(self.root/'release')
        old=read_json(self.root/'release/release.json')
        self.environment(old,**options,secrets_from=private)
        self.compose('up','-d','--wait','--wait-timeout','60','db')
        # Start from an empty schema: --clean only drops what is in the dump, so tables the failed release's
        # migrations added would stay behind (and their foreign keys would block dropping the old ones).
        self.compose('exec','-T','db','psql','-U','modelanvil','-d','modelanvil','-v','ON_ERROR_STOP=1','-c',
                     'DROP SCHEMA public CASCADE; CREATE SCHEMA public;')
        with self.reading(backup,'database.dump',old,password) as stream:
            self.compose('exec','-T','db','pg_restore','-U','modelanvil','-d','modelanvil','--exit-on-error','--no-owner',input_file=stream,timeout=3600)
        self.start()
        history=self.state.setdefault('failed_upgrades',[]);history.append({'version':failed_version,'release_retained':str(failed),'at':int(time.time())})
        write_json(self.root/'instance.json',self.state)

    def reading(self,backup,name,manifest,password):
        if not password:return (backup/name).open('rb')
        saved=read_json(backup/'backup.json')
        return self.opened_file(manifest['images']['api'],password,saved['id']+':'+name,backup/(name+'.sealed'))

    @staticmethod
    def protected(backup):
        """Whether a backup asks for a password."""
        return read_json(backup/'backup.json').get('schema_version')=='modelanvil.selfhost-backup.v2'

    def restore(self,backup,source,options,password=None):
        if self.root.exists():raise InstallError('Restore requires a new directory and isolated Docker project; live data is never overwritten.')
        manifest=release(source);saved=read_json(backup/'backup.json')
        version=saved.get('schema_version');protected=version=='modelanvil.selfhost-backup.v2'
        names={name+('.sealed' if protected else '') for name in BACKED_UP}
        if (version not in ('modelanvil.selfhost-backup.v1','modelanvil.selfhost-backup.v2') or saved.get('release')!=manifest['version'] or set(saved.get('files',{}))!=names
                or (protected and (saved.get('protection')!='scrypt-aes256gcm-1' or not re.fullmatch(r'[a-f0-9]{32}',str(saved.get('id')))))):
            raise InstallError('Use the complete verified backup and its matching release.')
        for name in names:
            path=backup/name
            if path.is_symlink() or not path.is_file() or sha(path)!=saved['files'][name]:raise InstallError('Backup checksum failed: '+name)
        if protected:
            if not password:raise InstallError('This backup has a password. Nothing was changed.')
            self.load_images(manifest,directory=source)
        def reading(name):return self.reading(backup,name,manifest,password if protected else None)
        # Everything is read to its end once before anything is created.
        try:
            with reading('.env') as stream:secret=stream.read(65536)
        except CannotOpen:raise InstallError('That password does not open this backup. Nothing was changed.') from None
        import tarfile
        from pathlib import PurePosixPath
        with reading('artifacts.tar') as stream,tarfile.open(fileobj=stream,mode='r|') as archive:
            for member in archive:
                path=PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or not (member.isdir() or member.isfile()):raise InstallError('Artifact backup contains an unsafe path or link.')
        with reading('database.dump') as stream:
            while stream.read(1024**2):pass
        with reading('instance.json') as stream:state=json.loads(stream.read(65536))
        private=self.parse_secrets(secret.decode())
        self.root.mkdir(parents=True,mode=0o700);self.root.chmod(0o700);shutil.copytree(source,self.root/'release')
        self.state=state;self.state['compose_project']='modelanvil-local-'+uuid.uuid4().hex[:12]
        self.environment(manifest,host=options.host,bind=options.bind,http_port=options.http_port,https_port=options.https_port,secrets_from=private)
        self.load_images(manifest);self.compose('up','-d','--wait','--wait-timeout','60','db')
        with reading('database.dump') as stream:self.compose('exec','-T','db','pg_restore','-U','modelanvil','-d','modelanvil','--exit-on-error','--no-owner',input_file=stream)
        with reading('artifacts.tar') as stream:self.compose('run','--rm','-T','--no-deps','migrate','tar','-C','/app/storage/artifacts','-xf','-',input_file=stream)
        self.compose('run','--rm','-T','migrate');self.launchers();return self.start()

    def change_key(self,*,dry_run=False,new_identity=False):
        """Give saved connections a new key and this server a new main secret. Run it again if it was stopped: it carries on.

        The old key stays beside the new one until every saved value has moved, so connections work at each point in between.
        """
        if 'MODELANVIL_OLD_SECRETS_KEYS' not in (self.root/'release/compose.yaml').read_text():raise InstallError('The installed release cannot change its key. Upgrade it first.')
        def ask(*flags):return json.loads(self.compose('exec','-T','api','python','manage.py','change_secrets_key','--json',*flags,timeout=1800))
        manifest=read_json(self.root/'release/release.json');options={k:self.state[k] for k in ('host','bind','http_port','https_port')}
        private=self.private_secrets(self.root/'.env');begun='MODELANVIL_OLD_SECRETS_KEYS' in private
        self.start()
        if dry_run:
            rows=ask('--dry-run')['connections']
            return {'dry_run':True,'connections':[{**row,'result':'failed' if row['result']=='failed' else 'would move'} for row in rows]}
        jobs=self.compose('exec','-T','api','python','-c',"import django;django.setup();from modelanvil.jobs.models import Job;print('jobs',Job.all_objects.filter(status__in=['queued','running','interrupted']).count())")
        if jobs.decode().split()[-2:]!=['jobs','0']:raise InstallError('The server restarts during this. Wait for or cancel active jobs first. Nothing was changed.')
        if not begun:
            main=private['DJANGO_SECRET_KEY']
            # Models and checkpoints signed so far stay recognized as this server's own.
            private.setdefault('MODELANVIL_PASSPORT_SIGNING_KEY',derived_seed(main,b'modelanvil-passport',b'ed25519-signing-key-v1'))
            private.setdefault('MODELANVIL_CHECKPOINT_SIGNING_KEY',derived_seed(main,b'modelanvil-remote-checkpoint',b'ed25519-checkpoint-signing-key-v1'))
            private.update(MODELANVIL_OLD_SECRETS_KEYS=private.get('MODELANVIL_SECRETS_KEY') or main,MODELANVIL_SECRETS_KEY=secrets.token_urlsafe(64),DJANGO_SECRET_KEY=secrets.token_urlsafe(64))
        if new_identity and 'MODELANVIL_OLD_PASSPORT_SIGNING_KEY' not in private:
            private.update(MODELANVIL_OLD_PASSPORT_SIGNING_KEY=private['MODELANVIL_PASSPORT_SIGNING_KEY'],MODELANVIL_PASSPORT_SIGNING_KEY=base64.b64encode(secrets.token_bytes(32)).decode())
        self.environment(manifest,**options,secrets_from=private);self.start()
        result=ask()
        if result['finished']:
            for name in ('MODELANVIL_OLD_SECRETS_KEYS','MODELANVIL_OLD_PASSPORT_SIGNING_KEY'):private.pop(name,None)
            self.environment(manifest,**options,secrets_from=private);self.start()
        return {'finished':result['finished'],'connections':result['connections'],**{k:result[k] for k in ('moved','current','failed','busy')},'passport_identity':result['identity'],
            'next':'Make a new backup. Backups from before this change still open with the key inside them.' if result['finished'] else 'Some connections were in use. Run the same command again.'}

    def diagnostics(self):
        return {'instance':{k:self.state[k] for k in ('compose_project','project','version','origin')},'containers':self.container_status(),
            'release_images':read_json(self.root/'release/release.json')['images'],'offline':True,'production_qualified':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    for name in ('install','initialize','start','stop','status','diagnostics','backup','uninstall','example','import-reference','upgrade','restore','change-key'):
        item=sub.add_parser(name);item.add_argument('--directory',type=Path,required=True)
        if name in ('install','restore'):
            item.add_argument('--release',type=Path,default=Path(__file__).resolve().parent);item.add_argument('--host',default='localhost');item.add_argument('--bind',default='127.0.0.1')
            item.add_argument('--http-port',type=int,default=8080);item.add_argument('--https-port',type=int,default=8443);item.add_argument('--credentials-stdin',action='store_true',help='Private JSON input; default uses interactive email/name/password prompts.')
        if name=='change-key':
            item.add_argument('--dry-run',action='store_true',help='Only list the saved connections and say which would move.')
            item.add_argument('--new-passport-identity',action='store_true',help='Also sign model passports with a new key, for when the old one may have leaked.')
        if name=='initialize':item.add_argument('--credentials-stdin',action='store_true')
        if name=='restore':item.add_argument('--backup',type=Path,required=True)
        if name=='upgrade':item.add_argument('--release',type=Path,required=True);item.add_argument('--backup',type=Path,required=True)
        if name=='start':item.add_argument('--open',action='store_true')
        if name=='backup':item.add_argument('--output',type=Path,required=True)
        if name in ('backup','upgrade'):item.add_argument('--password',action='store_true',help='Ask for a password and encrypt the backup with it. A forgotten password can not be recovered.')
        if name in ('backup','upgrade','restore'):item.add_argument('--password-stdin',action='store_true',help='Read the backup password from the first line of the input instead of asking.')
        if name in ('example','import-reference'):item.add_argument('--name',required=True)
        if name=='import-reference':item.add_argument('--file',type=Path,required=True);item.add_argument('--license',required=True)
    args=parser.parse_args();instance=Instance(args.directory)
    if args.action in ('install','initialize'):
        if args.credentials_stdin:credentials=json.loads(sys.stdin.buffer.read(8193))
        else:credentials={'email':input('Owner email: '),'name':input('Workspace name: '),'password':getpass.getpass('New owner password (12+ characters): ')}
        result=instance.install(args.release.resolve(),credentials,args) if args.action=='install' else instance.initialize(credentials)
    elif args.action=='restore':
        backup,password=args.backup.resolve(),None
        if instance.protected(backup):password=sys.stdin.readline().rstrip('\r\n') if args.password_stdin else getpass.getpass('Backup password: ')
        result=instance.restore(backup,args.release.resolve(),args,password)
    elif args.action in ('backup','upgrade'):
        password=new_password(args.password_stdin) if args.password or args.password_stdin else None
        if args.action=='backup':result=instance.backup(args.output.resolve(),password=password)
        else:result=instance.upgrade(args.release.resolve(),args.backup.resolve(),password)
    elif args.action=='start':
        result=instance.start()
        if args.open:webbrowser.open(instance.state['origin'])
    elif args.action=='change-key':result=instance.change_key(dry_run=args.dry_run,new_identity=args.new_passport_identity)
    elif args.action=='stop':instance.compose('stop');result={'stopped':True,'user_data_retained':True}
    elif args.action=='uninstall':instance.compose('down');result={'containers_removed':True,'user_data_and_volumes_retained':True,'directory':str(instance.root)}
    elif args.action in ('example','import-reference'):
        path=instance.root/'release/reference.json' if args.action=='example' else args.file.resolve()
        if args.action=='example':release(instance.root/'release')
        with path.open('rb') as stream:raw=stream.read(2*1024**2+1)
        if not 0<len(raw)<=2*1024**2:raise InstallError('Reference import exceeds2MiB.')
        command=['run','--rm','-T','--no-deps','migrate','python','manage.py','import_cpu_reference',
            '--tenant-id',instance.state['tenant'],'--project-id',instance.state['project'],'--name',args.name,'--license','MIT' if args.action=='example' else args.license]
        if args.action=='example':command+=['--example-worker-id',str(instance.state['worker_id'])]
        result=json.loads(instance.compose(*command,data=raw))
        write_json(instance.root/'last-import.json',result)
    else:result=instance.diagnostics()
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    try:main()
    except (InstallError,OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        print('ModelAnvil: '+str(exc) if isinstance(exc,InstallError) else 'ModelAnvil: installation operation failed. Check status, local Docker and the declared package limits.',file=sys.stderr);sys.exit(1)
