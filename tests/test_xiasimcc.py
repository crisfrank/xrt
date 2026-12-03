from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "xiasimcc.py"
SPEC = importlib.util.spec_from_file_location("xiasimcc_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
XIASIMCC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(XIASIMCC)


class TransformSourceTests(unittest.TestCase):
    def test_transforms_repository_vector_add(self) -> None:
        source_path = ROOT / "tests" / "vector_add.cu"
        transformed, launch_count = XIASIMCC.transform_source(
            source_path.read_text(encoding="utf-8"), str(source_path)
        )

        self.assertEqual(launch_count, 1)
        self.assertIn("::xia::sim::detail::enqueue_kernel(", transformed)
        self.assertIn(
            "::xia::sim::detail::bind_kernel(&vector_add_kernel",
            transformed,
        )
        self.assertNotIn("vector_add_kernel<<<", transformed)

    def test_rewrites_printf_only_in_device_functions(self) -> None:
        source = r"""
struct Formatter {
  void printf(const char *, int) {}
};

__device__ void helper(int value) {
  printf("helper=%d\\n", value);
}

__global__ void kernel(int value) {
  Formatter formatter;
  printf("plain=%d\\n", value);
  std::printf("std=%d\\n", value);
  ::printf("global=%d\\n", value);
  formatter.printf("member=%d\\n", value);
  const char *text = "printf(inside-string)";
  // printf("inside-comment");
}

void host(int value) {
  printf("host=%d\\n", value);
  std::printf("host-std=%d\\n", value);
}
"""
        transformed, launch_count = XIASIMCC.transform_source(source)

        self.assertEqual(launch_count, 0)
        self.assertEqual(transformed.count("::xiaSimDevicePrintf("), 4)
        self.assertIn('formatter.printf("member=%d\\\\n", value)', transformed)
        self.assertIn('printf("host=%d\\\\n", value)', transformed)
        self.assertIn('std::printf("host-std=%d\\\\n", value)', transformed)
        self.assertIn('"printf(inside-string)"', transformed)
        self.assertIn('// printf("inside-comment")', transformed)

    def test_raw_strings_with_custom_delimiters_are_ignored(self) -> None:
        source = r"""
const char *ordinary = R"tag(
  fake<<<dim3(1), dim3(1)>>>();
  __shared__ int not_really_code;
)tag";
const char8_t *prefixed = u8R"DELIM(atomicAdd(x, 1); <<< >>>)DELIM";

void real_kernel() {}
void launch() {
  real_kernel<<<dim3(1), dim3(1)>>>();
}
"""
        transformed, launch_count = XIASIMCC.transform_source(source)

        self.assertEqual(launch_count, 1)
        self.assertIn("fake<<<dim3(1), dim3(1)>>>()", transformed)
        self.assertIn("atomicAdd(x, 1); <<< >>>", transformed)
        self.assertNotIn("real_kernel<<<", transformed)

    def test_digit_separators_are_not_character_literals(self) -> None:
        source = """
void kernel() {}
void launch() {
  kernel<<<1'024, 2>>>();
}
"""
        transformed, launch_count = XIASIMCC.transform_source(source)

        self.assertEqual(launch_count, 1)
        self.assertIn("(1'024)", transformed)

    def test_template_angle_brackets_fail_explicitly(self) -> None:
        source = """
void kernel() {}
void launch() {
  kernel<<<make_grid<std::pair<int, int>>(4), 256>>>();
}
"""
        with self.assertRaisesRegex(
            XIASIMCC.TransformError, "template angle brackets"
        ):
            XIASIMCC.transform_source(source)


class CompilerArgumentTests(unittest.TestCase):
    def test_option_values_ending_in_cu_are_not_translation_units(self) -> None:
        arguments = [
            "-o",
            "out.cu",
            "-include",
            "helper.cu",
            "-Xclang",
            "plugin-option.cu",
            "actual.cu",
        ]

        self.assertEqual(XIASIMCC._find_cuda_source_indices(arguments), [6])

    def test_main_rewrites_only_input_and_adds_source_include_directory(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source_directory = directory / "source"
            source_directory.mkdir()
            source_path = source_directory / "kernel.cu"
            helper_path = source_directory / "helper.cu"
            output_path = directory / "out.cu"
            (source_directory / "local.h").write_text(
                "#define LOCAL_VALUE 1\n", encoding="utf-8"
            )
            helper_path.write_text("// forced include\n", encoding="utf-8")
            source_path.write_text(
                '#include "local.h"\n'
                "void kernel() {}\n"
                "void launch() { kernel<<<1, 1>>>(); }\n",
                encoding="utf-8",
            )

            completed = subprocess.CompletedProcess([], 0)
            with mock.patch.object(
                XIASIMCC.subprocess, "run", return_value=completed
            ) as run:
                result = XIASIMCC.main(
                    [
                        "--compiler",
                        sys.executable,
                        "--runtime-root",
                        str(ROOT),
                        "--",
                        "-c",
                        str(source_path),
                        "-o",
                        str(output_path),
                        "-include",
                        str(helper_path),
                    ]
                )

            self.assertEqual(result, 0)
            command = run.call_args.args[0]
            self.assertIn("-iquote", command)
            quote_index = command.index("-iquote")
            self.assertEqual(command[quote_index + 1], str(source_directory))
            self.assertIn(str(output_path), command)
            self.assertIn(str(helper_path), command)
            self.assertNotIn(str(source_path), command)
            transformed_inputs = [
                argument
                for argument in command
                if argument.endswith("-kernel.cpp")
            ]
            self.assertEqual(len(transformed_inputs), 1)


if __name__ == "__main__":
    unittest.main()
