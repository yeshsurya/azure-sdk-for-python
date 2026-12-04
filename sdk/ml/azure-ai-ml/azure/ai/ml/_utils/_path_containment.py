# ---------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# ---------------------------------------------------------
"""Helpers that keep local paths referenced from a spec (YAML) file inside the spec file's directory."""

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Optional, Union

from azure.ai.ml.exceptions import ErrorCategory, ErrorTarget, ValidationErrorType, ValidationException

ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR = "AZUREML_ALLOW_EXTERNAL_ARTIFACT_PATHS"

# Root directory of the spec file currently being loaded. ``None`` means no spec file is being loaded (e.g. entities
# constructed directly in Python), in which case no containment check is applied.
_SPEC_ROOT: ContextVar[Optional[Path]] = ContextVar("_azureml_spec_root", default=None)

# URI schemes have at least 2 characters, which excludes Windows drive letters like "C:".
_REMOTE_URI_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]+:")
_ARM_ID_PREFIXES = ("/subscriptions/", "/providers/")


class LocalPathContainmentError(ValidationException):
    """Raised when a local path escapes the directory it is required to stay within."""

    def __init__(self, message: str, no_personal_data_message: str) -> None:
        super().__init__(
            message=message,
            no_personal_data_message=no_personal_data_message,
            target=ErrorTarget.ARTIFACT,
            error_category=ErrorCategory.USER_ERROR,
            error_type=ValidationErrorType.INVALID_VALUE,
        )


def is_external_path_allowed() -> bool:
    """Whether the user explicitly opted in to local paths outside the spec directory / upload root.

    :return: True if the opt-in environment variable is set to a truthy value.
    :rtype: bool
    """
    return os.environ.get(ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, "").strip().lower() in ("1", "true", "yes")


@contextmanager
def spec_file_root(base_path: Union[str, os.PathLike]) -> Iterator[None]:
    """Mark that a spec file rooted at ``base_path`` is being loaded.

    Nested loads (e.g. a component file referenced from a pipeline job) keep the outermost root.

    :param base_path: The directory of the spec file being loaded.
    :type base_path: Union[str, os.PathLike]
    :return: A context manager.
    :rtype: Iterator[None]
    """
    if _SPEC_ROOT.get() is not None:
        yield
        return
    token = _SPEC_ROOT.set(Path(base_path).resolve())
    try:
        yield
    finally:
        _SPEC_ROOT.reset(token)


def _is_within(path: Path, root: Path) -> bool:
    try:
        norm_root = os.path.normcase(str(root))
        return os.path.commonpath([norm_root, os.path.normcase(str(path))]) == norm_root
    except ValueError:
        # different drives on Windows
        return False


def _resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return Path(os.path.abspath(path))


def validate_local_path_in_spec_dir(
    value: Any,
    base_path: Optional[Union[str, os.PathLike]],
    field_name: str,
) -> None:
    """Ensure a local path referenced from a spec file resolves inside the spec file's directory.

    No-op when no spec file is being loaded, when the opt-in environment variable is set, or when ``value`` is not a
    local path (e.g. remote URIs, ``azureml:`` references, ARM ids or inline dicts).

    :param value: The path value from the spec.
    :type value: Any
    :param base_path: The base path that relative ``value`` is resolved against.
    :type base_path: Optional[Union[str, os.PathLike]]
    :param field_name: The name of the field, used in the error message.
    :type field_name: str
    :raises LocalPathContainmentError: If the resolved path is outside the spec file's directory.
    """
    root = _SPEC_ROOT.get()
    if root is None or not value or not isinstance(value, (str, os.PathLike)) or is_external_path_allowed():
        return
    value_str = os.fspath(value)
    if not isinstance(value_str, str):
        return
    if value_str.lower().startswith("file:"):
        value_str = value_str[len("file:") :]
    elif _REMOTE_URI_PATTERN.match(value_str) or value_str.lower().startswith(_ARM_ID_PREFIXES):
        return

    path = Path(value_str)
    if not path.is_absolute():
        path = Path(base_path if base_path is not None else root, path)
    resolved = _resolve(path)
    if not _is_within(resolved, root):
        raise LocalPathContainmentError(
            message=(
                f"Local path for '{field_name}' resolves to '{resolved.as_posix()}', which is outside of the spec "
                f"file directory '{root.as_posix()}'. Local paths referenced from a spec file must stay within the "
                f"spec file directory. To allow external paths, set the environment variable "
                f"{ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR}=true."
            ),
            no_personal_data_message=(
                f"Local path for '{field_name}' resolves outside of the spec file directory. Set "
                f"{ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR}=true to allow external paths."
            ),
        )


def validate_symlink_in_upload_root(path: Union[str, os.PathLike], root: Union[str, os.PathLike]) -> None:
    """Ensure that ``path`` (possibly reached through symlinks) resolves inside the upload ``root``.

    :param path: The path found while walking the upload root.
    :type path: Union[str, os.PathLike]
    :param root: The resolved upload root.
    :type root: Union[str, os.PathLike]
    :raises LocalPathContainmentError: If the resolved path is outside of ``root`` and no opt-in is set.
    """
    if is_external_path_allowed():
        return
    resolved = _resolve(Path(path))
    if not _is_within(resolved, Path(root)):
        raise LocalPathContainmentError(
            message=(
                f"'{Path(path).as_posix()}' is a symbolic link that resolves to '{resolved.as_posix()}', which is "
                f"outside of the upload directory '{Path(root).as_posix()}'. Remove the link or set the environment "
                f"variable {ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR}=true to allow it."
            ),
            no_personal_data_message=(
                "A symbolic link in the upload directory resolves outside of it. Set "
                f"{ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR}=true to allow it."
            ),
        )
