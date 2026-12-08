from unittest import mock

from django.test import SimpleTestCase

from modelanvil.runners import gguf_engine_build

WHEEL = 'CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | '
NATIVE = ('CPU : SSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | '
          'AVX512_BF16 = 1 | AMX_INT8 = 1 | REPACK = 1 | ')
XEON = 'processor\t: 0\nflags\t\t: fpu sse2 avx avx2 avx512f avx512vbmi avx512_vnni avx512_bf16 amx_int8 avx_vnni\n'
LAPTOP = 'processor\t: 0\nflags\t\t: fpu sse2 avx avx2 fma\n'


class EngineBuildTests(SimpleTestCase):
    def test_parses_engine_features(self):
        self.assertEqual(gguf_engine_build.engine_features('CPU : AVX2 = 1 | AVX512 = 0 | NEON = 1 | '), {'AVX2', 'NEON'})

    def test_portable_wheel_on_avx512_cpu_gets_advice(self):
        result = gguf_engine_build.report(WHEEL, XEON)
        self.assertEqual(result['missing'], ['AMX_INT8', 'AVX512', 'AVX512_BF16', 'AVX512_VBMI', 'AVX512_VNNI', 'AVX_VNNI'])
        self.assertIn('make engine-native', result['advice'])

    def test_native_build_has_no_advice(self):
        result = gguf_engine_build.report(NATIVE, XEON)
        self.assertEqual(result['missing'], [])
        self.assertIsNone(result['advice'])

    def test_avx2_cpu_needs_nothing_more(self):
        self.assertIsNone(gguf_engine_build.report(WHEEL, LAPTOP)['advice'])

    def test_no_cpuinfo_means_no_advice(self):
        # macOS and Windows have no /proc/cpuinfo: never guess
        self.assertIsNone(gguf_engine_build.report(WHEEL, '')['advice'])

    def test_warns_once_and_never_raises(self):
        with mock.patch.object(gguf_engine_build, '_warned', False), \
                mock.patch.object(gguf_engine_build, 'report', return_value={'advice': 'rebuild'}) as probe, \
                self.assertLogs('modelanvil.runners.gguf_engine_build', 'WARNING'):
            gguf_engine_build.warn_once()
            gguf_engine_build.warn_once()
        self.assertEqual(probe.call_count, 1)
        with mock.patch.object(gguf_engine_build, '_warned', False), \
                mock.patch.object(gguf_engine_build, 'report', side_effect=OSError):
            gguf_engine_build.warn_once()
