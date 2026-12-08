from django.core.management.base import BaseCommand

from modelanvil.runners import gguf_engine_build


class Command(BaseCommand):
    help = 'Check whether the GGUF engine uses every instruction set this CPU supports.'

    def handle(self, *args, **options):
        result = gguf_engine_build.report()
        if not result['available']:
            self.stdout.write('GGUF engine not installed (requirements.inference.txt).')
            return
        self.stdout.write('Engine built with: ' + (', '.join(result['engine']) or 'none listed'))
        if result['cpu']:
            self.stdout.write('This CPU supports: ' + ', '.join(result['cpu']))
        from modelanvil.runners.gguf_runtime import EXPERIMENTAL_GPU_FLAG, gpu_backends
        gpus = gpu_backends()
        if gpus:
            self.stdout.write('GPU for GGUF chat: ' + ', '.join(f'{device} ({backend})' for device, backend in gpus.items()))
        else:
            self.stdout.write('GPU for GGUF chat: none (Apple Metal is used automatically; CUDA builds need '
                              f'{EXPERIMENTAL_GPU_FLAG}=1).')
        if result['advice']:
            self.stdout.write(self.style.WARNING(result['advice']))
        else:
            self.stdout.write(self.style.SUCCESS('The engine uses every instruction set it can on this CPU.'))
