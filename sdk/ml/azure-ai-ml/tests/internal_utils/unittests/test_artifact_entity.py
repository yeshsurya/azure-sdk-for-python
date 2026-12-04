import os
from pathlib import Path

import pytest

from azure.ai.ml import load_data, load_job
from azure.ai.ml.entities._load_functions import load_code
from azure.ai.ml._utils._path_containment import ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, LocalPathContainmentError
from azure.ai.ml.entities._assets import Code, Data


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestArtifactEntity:
    def test_eq_neq(self) -> None:
        data = Data(name="name", version="16", path=".")
        same_data = Data(name="name", version="16", path=".")
        diff_data = Data(name=data.name, version=data.version, path=data.path, description="different dataset")

        assert data == same_data != diff_data


@pytest.fixture
def spec_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project dir containing a spec dir with a ``src`` folder, and a sibling ``outside`` folder."""
    monkeypatch.delenv(ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, raising=False)
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "main.py").write_text("print('hi')")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    return project


def _write_code_spec(project: Path, path_value: str) -> Path:
    spec = project / "code.yml"
    spec.write_text(f"name: my-code\nversion: '1'\npath: {path_value}\n")
    return spec


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestArtifactPathContainment:
    def test_relative_escape_rejected(self, spec_project: Path) -> None:
        with pytest.raises(LocalPathContainmentError, match="outside of the spec file directory"):
            load_code(_write_code_spec(spec_project, "../outside"))

    def test_absolute_path_outside_rejected(self, spec_project: Path) -> None:
        outside = (spec_project.parent / "outside").resolve().as_posix()
        with pytest.raises(LocalPathContainmentError, match="'path'"):
            load_code(_write_code_spec(spec_project, outside))

    def test_params_override_escape_rejected(self, spec_project: Path) -> None:
        with pytest.raises(LocalPathContainmentError):
            load_code(_write_code_spec(spec_project, "./src"), params_override=[{"path": "../outside"}])

    def test_in_project_path_allowed(self, spec_project: Path) -> None:
        code = load_code(_write_code_spec(spec_project, "./src"))
        assert Path(code.path) == (spec_project / "src").resolve()

    def test_opt_in_allows_external_path(self, spec_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, "true")
        code = load_code(_write_code_spec(spec_project, "../outside"))
        assert Path(code.path) == (spec_project.parent / "outside").resolve()

    @pytest.mark.parametrize(
        "remote_path",
        [
            "azureml://datastores/workspaceblobstore/paths/data/",
            "https://account.blob.core.windows.net/container/data/",
            "abfss://fs@account.dfs.core.windows.net/data/",
            "wasbs://container@account.blob.core.windows.net/data/",
        ],
    )
    def test_remote_uris_unaffected(self, spec_project: Path, remote_path: str) -> None:
        spec = spec_project / "data.yml"
        spec.write_text(f"name: my-data\nversion: '1'\ntype: uri_folder\npath: {remote_path}\n")
        assert load_data(spec).path == remote_path

    def test_sdk_constructed_entity_unaffected(self, spec_project: Path) -> None:
        code = Code(name="my-code", path="../outside", base_path=str(spec_project))
        assert Path(code.path) == (spec_project.parent / "outside").resolve()

    def test_job_code_escape_rejected(self, spec_project: Path) -> None:
        spec = spec_project / "job.yml"
        spec.write_text(
            "type: command\ncommand: python main.py\ncode: ../outside\n"
            "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\ncompute: azureml:cpu-cluster\n"
        )
        # must not silently fall back to treating the value as an "azureml:" reference
        with pytest.raises(LocalPathContainmentError, match="'code'"):
            load_job(spec)

    def test_symlink_escape_rejected(self, spec_project: Path) -> None:
        link = spec_project / "link"
        try:
            os.symlink(spec_project.parent / "outside", link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not supported in this environment")
        with pytest.raises(LocalPathContainmentError):
            load_code(_write_code_spec(spec_project, "./link"))
