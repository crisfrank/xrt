#!/usr/bin/env python3
"""Compile a CUDA-style source file for the XIA host-reference simulator.

This is a bring-up compiler driver, not the final XIA device compiler. It
lowers CUDA launch syntax to the stable XIA SIM runtime boundary, then invokes
the selected C++ compiler. Kernel bodies execute through the explicitly named
host-reference-v1 executor.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence


class TransformError(RuntimeError):
    pass


_KERNEL_NAME = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Za-z_][A-Za-z0-9_]*"
)

_DEVICE_FUNCTION_QUALIFIER = re.compile(
    r"\b__(?:global|device)__\b"
)

_PRINTF_CALL = re.compile(r"\bprintf\b(?=\s*\()")


_RAW_STRING_PREFIXES = ("u8R\"", "uR\"", "UR\"", "LR\"", "R\"")

# Options whose following argument is data for the option, not an input
# translation unit. Joined forms such as -Ipath and --sysroot=path are already
# ignored because they begin with '-'.
_COMPILER_OPTIONS_WITH_SEPARATE_VALUE = frozenset(
    {
        "--config",
        "--cuda-path",
        "--gcc-toolchain",
        "--offload-arch",
        "--output",
        "--sysroot",
        "--target",
        "-B",
        "-D",
        "-F",
        "-I",
        "-L",
        "-MF",
        "-MJ",
        "-MQ",
        "-MT",
        "-T",
        "-U",
        "-Xarch_device",
        "-Xarch_host",
        "-Xassembler",
        "-Xclang",
        "-Xcuda-fatbinary",
        "-Xcuda-ptxas",
        "-Xlinker",
        "-Xpreprocessor",
        "-arch",
        "-dependency-file",
        "-gcc-toolchain",
        "-idirafter",
        "-iframework",
        "-imacros",
        "-include",
        "-include-pch",
        "-iprefix",
        "-iquote",
        "-isystem",
        "-isysroot",
        "-ivfsoverlay",
        "-iwithprefix",
        "-iwithprefixbefore",
        "-l",
        "-mllvm",
        "-o",
        "-resource-dir",
        "-target",
        "-u",
        "-working-directory",
        "-x",
        "-z",
    }
)


def _raw_string_end(text: str, index: int) -> int | None:
    prefix = next(
        (
            candidate
            for candidate in _RAW_STRING_PREFIXES
            if text.startswith(candidate, index)
        ),
        None,
    )
    if prefix is None:
        return None
    if index > 0 and (text[index - 1].isalnum() or text[index - 1] == "_"):
        return None

    delimiter_start = index + len(prefix)
    cursor = delimiter_start
    while cursor < len(text) and text[cursor] != "(":
        character = text[cursor]
        if (
            cursor - delimiter_start >= 16
            or character.isspace()
            or character in {")", "\\"}
            or ord(character) < 0x20
        ):
            raise TransformError("invalid C++ raw string delimiter")
        cursor += 1
    if cursor >= len(text):
        raise TransformError("unterminated C++ raw string delimiter")

    delimiter = text[delimiter_start:cursor]
    terminator = ")" + delimiter + '"'
    closing = text.find(terminator, cursor + 1)
    if closing < 0:
        raise TransformError("unterminated C++ raw string literal")
    return closing + len(terminator)


def _is_digit_separator(text: str, index: int) -> bool:
    if (
        text[index] != "'"
        or index == 0
        or index + 1 >= len(text)
        or not text[index + 1].isalnum()
    ):
        return False

    token_start = index - 1
    while token_start >= 0 and (
        text[token_start].isalnum() or text[token_start] in {"_", ".", "'"}
    ):
        token_start -= 1
    prefix = text[token_start + 1 : index]
    return bool(prefix) and (
        prefix[0].isdigit()
        or (prefix[0] == "." and len(prefix) > 1 and prefix[1].isdigit())
    )


def _skip_quoted_or_comment(text: str, index: int) -> int | None:
    if text.startswith("//", index):
        newline = text.find("\n", index + 2)
        return len(text) if newline < 0 else newline

    if text.startswith("/*", index):
        end = text.find("*/", index + 2)
        if end < 0:
            raise TransformError("unterminated block comment")
        return end + 2

    raw_string_end = _raw_string_end(text, index)
    if raw_string_end is not None:
        return raw_string_end

    if text[index] not in {'"', "'"}:
        return None
    if text[index] == "'" and _is_digit_separator(text, index):
        return None

    quote = text[index]
    cursor = index + 1
    while cursor < len(text):
        if text[cursor] == "\\":
            cursor += 2
            continue
        if text[cursor] == quote:
            return cursor + 1
        cursor += 1
    raise TransformError("unterminated string or character literal")


def _code_only(text: str) -> str:
    result = list(text)
    cursor = 0
    while cursor < len(text):
        skipped = _skip_quoted_or_comment(text, cursor)
        if skipped is None:
            cursor += 1
            continue
        for index in range(cursor, skipped):
            if result[index] != "\n":
                result[index] = " "
        cursor = skipped
    return "".join(result)


def _find_matching_brace(code: str, opening: int) -> int:
    depth = 1
    cursor = opening + 1
    while cursor < len(code):
        if code[cursor] == "{":
            depth += 1
        elif code[cursor] == "}":
            depth -= 1
            if depth == 0:
                return cursor
        cursor += 1
    raise TransformError("device function body is missing the closing }")


def _device_function_body_ranges(source: str) -> list[tuple[int, int]]:
    """Return bodies of __global__/__device__ definitions in source.

    The source rewriter intentionally recognizes only function definitions
    carrying an explicit CUDA device qualifier. Strings and comments have
    already been blanked in the same-width code view, so returned offsets also
    address the original source.
    """

    code = _code_only(source)
    ranges: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for qualifier in _DEVICE_FUNCTION_QUALIFIER.finditer(code):
        parentheses = brackets = 0
        cursor = qualifier.end()
        while cursor < len(code):
            character = code[cursor]
            if character == "(":
                parentheses += 1
            elif character == ")":
                parentheses -= 1
            elif character == "[":
                brackets += 1
            elif character == "]":
                brackets -= 1
            elif character == ";" and parentheses == 0 and brackets == 0:
                break
            elif character == "{" and parentheses == 0 and brackets == 0:
                closing = _find_matching_brace(code, cursor)
                body = (cursor + 1, closing)
                if body not in seen:
                    seen.add(body)
                    ranges.append(body)
                break

            if min(parentheses, brackets) < 0:
                raise TransformError(
                    "unbalanced delimiter in device function declaration"
                )
            cursor += 1

    return ranges


def _rewrite_device_printf_calls(source: str) -> tuple[str, int]:
    code = _code_only(source)
    replacements: list[tuple[int, int, str]] = []

    for body_start, body_end in _device_function_body_ranges(source):
        for match in _PRINTF_CALL.finditer(code, body_start, body_end):
            call_start = match.start()
            replacement_start = call_start

            if code[max(0, call_start - 5) : call_start] == "std::":
                replacement_start = call_start - 5
            elif code[max(0, call_start - 2) : call_start] == "::":
                namespace_start = call_start - 2
                if namespace_start > 0 and (
                    code[namespace_start - 1].isalnum()
                    or code[namespace_start - 1] == "_"
                ):
                    # A member such as formatter::printf is not the C printf.
                    continue
                replacement_start = namespace_start
            elif call_start > 0 and code[call_start - 1] == ".":
                continue
            elif call_start > 1 and code[call_start - 2 : call_start] == "->":
                continue

            replacements.append(
                (replacement_start, match.end(), "::xiaSimDevicePrintf")
            )

    transformed = source
    for start, end, replacement in reversed(replacements):
        transformed = transformed[:start] + replacement + transformed[end:]
    return transformed, len(replacements)


def _find_configuration_end(text: str, start: int) -> int:
    parentheses = brackets = braces = 0
    cursor = start
    while cursor < len(text):
        skipped = _skip_quoted_or_comment(text, cursor)
        if skipped is not None:
            cursor = skipped
            continue

        character = text[cursor]
        if (
            text.startswith(">>>", cursor)
            and parentheses == 0
            and brackets == 0
            and braces == 0
        ):
            return cursor
        if character in {"<", ">"}:
            raise TransformError(
                "template angle brackets and comparison/shift operators are "
                "not supported in a kernel launch configuration; compute the "
                "value in a variable before the launch"
            )
        if character == "(":
            parentheses += 1
        elif character == ")":
            parentheses -= 1
        elif character == "[":
            brackets += 1
        elif character == "]":
            brackets -= 1
        elif character == "{":
            braces += 1
        elif character == "}":
            braces -= 1

        if min(parentheses, brackets, braces) < 0:
            raise TransformError("unbalanced delimiter in launch configuration")
        cursor += 1
    raise TransformError("kernel launch is missing the closing >>>")


def _find_closing_parenthesis(text: str, opening: int) -> int:
    depth = 1
    cursor = opening + 1
    while cursor < len(text):
        skipped = _skip_quoted_or_comment(text, cursor)
        if skipped is not None:
            cursor = skipped
            continue

        if text[cursor] == "(":
            depth += 1
        elif text[cursor] == ")":
            depth -= 1
            if depth == 0:
                return cursor
        cursor += 1
    raise TransformError("kernel argument list is missing the closing )")


def _split_top_level(text: str) -> list[str]:
    pieces: list[str] = []
    parentheses = brackets = braces = 0
    piece_start = 0
    cursor = 0
    while cursor < len(text):
        skipped = _skip_quoted_or_comment(text, cursor)
        if skipped is not None:
            cursor = skipped
            continue

        character = text[cursor]
        if character == "(":
            parentheses += 1
        elif character == ")":
            parentheses -= 1
        elif character == "[":
            brackets += 1
        elif character == "]":
            brackets -= 1
        elif character == "{":
            braces += 1
        elif character == "}":
            braces -= 1
        elif (
            character == ","
            and parentheses == 0
            and brackets == 0
            and braces == 0
        ):
            pieces.append(text[piece_start:cursor].strip())
            piece_start = cursor + 1
        cursor += 1

    pieces.append(text[piece_start:].strip())
    if any(not piece for piece in pieces):
        raise TransformError("empty item in kernel launch configuration")
    return pieces


def _validate_supported_subset(source: str) -> None:
    code = _code_only(source)
    unsupported = (
        ("__shared__", "shared memory"),
        ("__syncthreads", "block barriers"),
        ("atomicAdd", "atomics"),
        ("atomicSub", "atomics"),
        ("atomicExch", "atomics"),
        ("atomicCAS", "atomics"),
    )
    for spelling, feature in unsupported:
        if re.search(rf"\b{re.escape(spelling)}\b", code):
            raise TransformError(
                f"{feature} ({spelling}) are not supported by "
                "host-reference-v1"
            )


def transform_source(source: str, source_name: str = "<input>") -> tuple[str, int]:
    source, _ = _rewrite_device_printf_calls(source)

    _validate_supported_subset(source)

    replacements: list[tuple[int, int, str]] = []
    cursor = 0
    while cursor < len(source):
        skipped = _skip_quoted_or_comment(source, cursor)
        if skipped is not None:
            cursor = skipped
            continue
        if not source.startswith("<<<", cursor):
            cursor += 1
            continue

        callee_end = cursor
        while callee_end > 0 and source[callee_end - 1].isspace():
            callee_end -= 1
        callee_start = callee_end
        while callee_start > 0 and (
            source[callee_start - 1].isalnum()
            or source[callee_start - 1] in {"_", ":"}
        ):
            callee_start -= 1
        callee = source[callee_start:callee_end]
        if not _KERNEL_NAME.fullmatch(callee):
            raise TransformError(
                f"{source_name}: unsupported kernel callee before <<<; "
                "use a plain or namespace-qualified kernel name"
            )

        configuration_end = _find_configuration_end(source, cursor + 3)
        call_open = configuration_end + 3
        while call_open < len(source) and source[call_open].isspace():
            call_open += 1
        if call_open >= len(source) or source[call_open] != "(":
            raise TransformError(
                f"{source_name}: expected a kernel argument list after >>>"
            )
        call_close = _find_closing_parenthesis(source, call_open)

        configuration = _split_top_level(
            source[cursor + 3 : configuration_end]
        )
        if len(configuration) < 2 or len(configuration) > 4:
            raise TransformError(
                f"{source_name}: a launch needs grid, block, and optionally "
                "shared-memory and stream arguments"
            )

        grid = configuration[0]
        block = configuration[1]
        shared_memory = configuration[2] if len(configuration) >= 3 else "0"
        stream = configuration[3] if len(configuration) >= 4 else "nullptr"
        arguments = source[call_open + 1 : call_close].strip()
        bound_arguments = f", {arguments}" if arguments else ""
        replacement = (
            '::xia::sim::detail::enqueue_kernel('
            f'"{callee}", ({grid}), ({block}), '
            f"static_cast<std::size_t>({shared_memory}), ({stream}), "
            f"::xia::sim::detail::bind_kernel(&{callee}{bound_arguments}))"
        )
        replacements.append((callee_start, call_close + 1, replacement))
        cursor = call_close + 1

    transformed = source
    for start, end, replacement in reversed(replacements):
        transformed = transformed[:start] + replacement + transformed[end:]

    escaped_name = source_name.replace("\\", "\\\\").replace('"', '\\"')
    prologue = (
        "#define XIA_SIM_HOST_REFERENCE 1\n"
        f'#line 1 "{escaped_name}"\n'
    )
    return prologue + transformed, len(replacements)


def _remove_cuda_language_options(arguments: Sequence[str]) -> list[str]:
    result: list[str] = []
    cursor = 0
    options_without_values = {
        "--cuda-host-only",
        "--cuda-device-only",
        "-nocudainc",
        "-nocudalib",
    }
    while cursor < len(arguments):
        argument = arguments[cursor]
        if argument in options_without_values:
            cursor += 1
            continue
        if argument == "-x" and cursor + 1 < len(arguments):
            if arguments[cursor + 1] == "cuda":
                cursor += 2
                continue
        result.append(argument)
        cursor += 1
    return result


def _find_cuda_source_indices(arguments: Sequence[str]) -> list[int]:
    result: list[int] = []
    positional_only = False
    cursor = 0
    while cursor < len(arguments):
        argument = arguments[cursor]
        if not positional_only and argument == "--":
            positional_only = True
            cursor += 1
            continue
        if (
            not positional_only
            and argument in _COMPILER_OPTIONS_WITH_SEPARATE_VALUE
        ):
            cursor += 2
            continue
        if not positional_only and argument.startswith("-"):
            cursor += 1
            continue
        if argument.lower().endswith(".cu"):
            result.append(cursor)
        cursor += 1
    return result


def _source_include_arguments(source_arguments: Sequence[Path]) -> list[str]:
    result: list[str] = []
    seen: set[Path] = set()
    for source_path in source_arguments:
        parent = source_path.parent
        if parent in seen:
            continue
        seen.add(parent)
        result.extend(("-iquote", str(parent)))
    return result


def _is_link_step(arguments: Iterable[str]) -> bool:
    non_linking = {"-c", "-S", "-E", "-fsyntax-only"}
    return not any(argument in non_linking for argument in arguments)


def _find_runtime_library(root: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit).expanduser().resolve()

    environment = os.environ.get("XIA_SIM_RUNTIME_LIBRARY")
    if environment:
        return Path(environment).expanduser().resolve()

    candidates = (
        root / "build" / "libxia_sim_runtime.a",
        root / "lib" / "libxia_sim_runtime.a",
        root / "lib64" / "libxia_sim_runtime.a",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile CUDA-style source for the XIA host-reference simulator. "
            "Unrecognized options are passed to the selected C++ compiler."
        )
    )
    parser.add_argument(
        "--compiler",
        default=os.environ.get("XIA_CLANGXX", "clang++"),
        help="C++ compiler to invoke (default: XIA_CLANGXX or clang++)",
    )
    parser.add_argument(
        "--runtime-root",
        help="XIA SIM source/install prefix used to find include and lib",
    )
    parser.add_argument(
        "--runtime-library",
        help="path to libxia_sim_runtime.a for a link step",
    )
    parser.add_argument(
        "--emit-transformed",
        metavar="PATH",
        help="also write the transformed source to PATH",
    )
    parser.add_argument(
        "--transform-only",
        action="store_true",
        help="write --emit-transformed output without invoking the compiler",
    )
    parser.add_argument(
        "--keep-transformed",
        action="store_true",
        help="write <source>.xiasim.cpp beside each input",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "compiler_arguments",
        nargs=argparse.REMAINDER,
        help="source files and options for the underlying compiler",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    options = parser.parse_args(argv)
    arguments = list(options.compiler_arguments)
    if arguments and arguments[0] == "--":
        arguments.pop(0)
    if not arguments:
        parser.error("no compiler arguments or .cu input were provided")

    script = Path(__file__).resolve()
    inferred_root = script.parent.parent
    root = (
        Path(options.runtime_root).expanduser().resolve()
        if options.runtime_root
        else inferred_root
    )
    include_directory = root / "include"
    if not (include_directory / "cuda_runtime.h").is_file():
        parser.error(
            f"cannot find {include_directory / 'cuda_runtime.h'}; "
            "pass --runtime-root"
        )

    source_indices = _find_cuda_source_indices(arguments)
    source_arguments = [
        Path(arguments[index]).expanduser().resolve()
        for index in source_indices
    ]
    if not source_arguments:
        parser.error("at least one .cu source file is required")
    if options.emit_transformed and len(source_arguments) != 1:
        parser.error("--emit-transformed requires exactly one .cu input")

    compiler = shutil.which(options.compiler) or options.compiler
    if not Path(compiler).exists() and shutil.which(compiler) is None:
        parser.error(f"compiler not found: {options.compiler}")

    try:
        with tempfile.TemporaryDirectory(prefix="xiasimcc-") as temporary:
            temporary_directory = Path(temporary)
            transformed_arguments = list(arguments)
            launch_count = 0

            for source_number, (argument_index, source_path) in enumerate(
                zip(source_indices, source_arguments)
            ):
                source = source_path.read_text(encoding="utf-8")
                transformed, count = transform_source(source, str(source_path))
                launch_count += count
                transformed_path = temporary_directory / (
                    f"{source_number}-{source_path.stem}.cpp"
                )
                transformed_path.write_text(transformed, encoding="utf-8")
                transformed_arguments[argument_index] = str(transformed_path)

                if options.keep_transformed:
                    kept = source_path.with_suffix(".xiasim.cpp")
                    kept.write_text(transformed, encoding="utf-8")
                if options.emit_transformed:
                    Path(options.emit_transformed).expanduser().write_text(
                        transformed, encoding="utf-8"
                    )

            if options.transform_only:
                if not options.emit_transformed and not options.keep_transformed:
                    parser.error(
                        "--transform-only also needs --emit-transformed or "
                        "--keep-transformed"
                    )
                return 0

            rewritten = _remove_cuda_language_options(transformed_arguments)

            if not any(argument.startswith("-std=") for argument in rewritten):
                rewritten.insert(0, "-std=c++17")
            rewritten.insert(0, f"-I{include_directory}")
            rewritten[0:0] = _source_include_arguments(source_arguments)

            if _is_link_step(rewritten):
                runtime_library = _find_runtime_library(
                    root, options.runtime_library
                )
                if runtime_library is None or not runtime_library.is_file():
                    parser.error(
                        "cannot find libxia_sim_runtime.a; build the runtime or "
                        "pass --runtime-library"
                    )
                rewritten.extend((str(runtime_library), "-pthread"))

            command = [compiler, *rewritten]
            if options.verbose:
                print(
                    f"xiasimcc: executor=host-reference-v1, "
                    f"lowered_launches={launch_count}",
                    file=sys.stderr,
                )
                print(
                    "xiasimcc: " + " ".join(shlex.quote(item) for item in command),
                    file=sys.stderr,
                )
            return subprocess.run(command, check=False).returncode
    except (OSError, UnicodeError, TransformError) as error:
        print(f"xiasimcc: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
