import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from azure.ai.ml import Input, load_component, load_data, load_job
from azure.ai.ml.entities._load_functions import load_code
from azure.ai.ml._utils._path_containment import ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, LocalPathContainmentError
from azure.ai.ml.entities._assets import Code, Data
from azure.ai.ml.entities._component._additional_includes import AdditionalIncludes
from azure.ai.ml.entities._component.code import ComponentIgnoreFile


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
        with pytest.raises(LocalPathContainmentError, match="outside of the spec root directory"):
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


_JOB_HEADER = (
    "type: command\ncommand: python main.py\ncode: ./src\n"
    "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\ncompute: azureml:cpu-cluster\n"
)


def _symlink_or_skip(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported in this environment")


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestPathContainmentPolicy:
    def test_git_root_allows_sibling_dir(self, spec_project: Path) -> None:
        (spec_project.parent / ".git").mkdir()
        code = load_code(_write_code_spec(spec_project, "../outside"))
        assert Path(code.path) == (spec_project.parent / "outside").resolve()

    def test_git_file_marks_root(self, spec_project: Path) -> None:
        # git worktrees/submodules use a ".git" file instead of a directory
        (spec_project.parent / ".git").write_text("gitdir: elsewhere")
        load_code(_write_code_spec(spec_project, "../outside"))

    def test_escape_from_git_root_rejected(self, spec_project: Path) -> None:
        repo = spec_project.parent / "outside"
        (repo / ".git").mkdir()
        spec_dir = repo / "specs"
        spec_dir.mkdir()
        with pytest.raises(LocalPathContainmentError, match="git repository"):
            load_code(_write_code_spec(spec_dir, "../../project/src"))

    def test_nested_component_file_outside_root_rejected(self, spec_project: Path) -> None:
        outside = spec_project.parent / "outside"
        (outside / "component.yml").write_text(
            "type: command\nname: c\ncommand: echo hi\n"
            "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\n"
        )
        spec = spec_project / "pipeline.yml"
        spec.write_text("type: pipeline\njobs:\n  a:\n    type: command\n    component: ../outside/component.yml\n")
        with pytest.raises(LocalPathContainmentError):
            load_job(spec)

    def test_nested_component_code_checked_against_top_level_root(self, spec_project: Path) -> None:
        components = spec_project / "components"
        components.mkdir()
        (components / "component.yml").write_text(
            "type: command\nname: c\ncommand: echo hi\ncode: ../../outside\n"
            "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\n"
        )
        spec = spec_project / "pipeline.yml"
        spec.write_text("type: pipeline\njobs:\n  a:\n    type: command\n    component: ./components/component.yml\n")
        with pytest.raises(LocalPathContainmentError, match="'code'"):
            load_job(spec)

        # the component's own code dir is resolved against the component file, and allowed within the root
        (components / "component.yml").write_text(
            "type: command\nname: c\ncommand: echo hi\ncode: ../src\n"
            "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\n"
        )
        load_job(spec)

    @pytest.mark.parametrize(
        "path_value",
        ["azureml:/../../outside", "foo:/../../outside", "file:../outside"],
    )
    def test_scheme_like_local_paths_rejected(self, spec_project: Path, path_value: str) -> None:
        spec = spec_project / "data.yml"
        spec.write_text(f"name: my-data\nversion: '1'\ntype: uri_folder\npath: {path_value}\n")
        with pytest.raises(LocalPathContainmentError):
            load_data(spec)

    def test_mlflow_run_uri_unaffected(self, spec_project: Path) -> None:
        spec = spec_project / "data.yml"
        spec.write_text("name: my-data\nversion: '1'\ntype: uri_folder\npath: runs:/run-id/model\n")
        load_data(spec)

    @pytest.mark.parametrize("input_path", ["../outside", "{outside}", "file:../outside"])
    def test_job_input_escape_rejected(self, spec_project: Path, input_path: str) -> None:
        input_path = input_path.format(outside=(spec_project.parent / "outside").resolve().as_posix())
        spec = spec_project / "job.yml"
        spec.write_text(_JOB_HEADER + f"inputs:\n  x:\n    type: uri_folder\n    path: {input_path}\n")
        with pytest.raises(LocalPathContainmentError, match="inputs"):
            load_job(spec)

    def test_job_input_override_escape_rejected(self, spec_project: Path) -> None:
        spec = spec_project / "job.yml"
        spec.write_text(_JOB_HEADER + "inputs:\n  x:\n    type: uri_folder\n    path: ./src\n")
        load_job(spec)
        with pytest.raises(LocalPathContainmentError):
            load_job(spec, params_override=[{"inputs.x.path": "../outside"}])

    def test_job_input_remote_and_primitive_values_allowed(self, spec_project: Path) -> None:
        spec = spec_project / "job.yml"
        spec.write_text(
            _JOB_HEADER + "inputs:\n"
            "  a:\n    type: uri_folder\n    path: azureml:my-data:1\n"
            "  b:\n    type: uri_folder\n    path: azureml://datastores/blob/paths/data/\n"
            "  c:\n    type: uri_file\n    path: https://example.com/data.csv\n"
            "  d: 1\n"
            "  e: ../not-a-path\n"
        )
        load_job(spec)

    def test_pipeline_node_input_escape_rejected(self, spec_project: Path) -> None:
        spec = spec_project / "pipeline.yml"
        spec.write_text(
            "type: pipeline\ninputs:\n  p: 1\njobs:\n  a:\n    type: command\n    command: echo ${{inputs.x}}\n"
            "    environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\n"
            "    inputs:\n      x:\n        type: uri_folder\n        path: ../outside\n"
            "      y: ${{parent.inputs.p}}\n"
        )
        with pytest.raises(LocalPathContainmentError):
            load_job(spec)

    def test_missing_zip_include_stem_symlink_rejected(self, spec_project: Path) -> None:
        _symlink_or_skip(spec_project.parent / "outside", spec_project / "shared")
        spec = spec_project / "component.yml"
        spec.write_text(
            "type: command\nname: c\ncommand: echo hi\ncode: ./src\nadditional_includes:\n  - ./shared.zip\n"
            "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\n"
        )
        with pytest.raises(LocalPathContainmentError, match="additional_includes"):
            load_component(spec)

    @pytest.mark.usefixtures("enable_internal_components")
    def test_internal_component_sidecar_escape_rejected(self, spec_project: Path) -> None:
        spec = spec_project / "component.yml"
        spec.write_text(
            "$schema: https://componentsdk.azureedge.net/jsonschema/CommandComponent.json\n"
            "name: c\nversion: 0.0.1\ntype: CommandComponent\ninputs: {}\noutputs: {}\ncommand: echo hi\n"
        )
        (spec_project / "component.additional_includes").write_text("../outside\n")
        with pytest.raises(LocalPathContainmentError, match="additional_includes"):
            load_component(spec)

        (spec_project / "component.additional_includes").write_text("./src\n")
        load_component(spec)


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestAdditionalIncludesCopyBoundary:
    def test_copy_rejects_symlink_out_of_boundary(self, spec_project: Path) -> None:

        _symlink_or_skip(spec_project.parent / "outside" / "secret.txt", spec_project / "src" / "leak.txt")
        dst = spec_project.parent / "dst"
        with pytest.raises(LocalPathContainmentError):
            AdditionalIncludes._copy(
                spec_project / "src",
                dst,
                ignore_file=ComponentIgnoreFile(spec_project / "src"),
                boundary=(spec_project / "src").resolve(),
            )
        assert not (dst / "leak.txt").exists()

    def test_copy_allows_symlink_inside_boundary(self, spec_project: Path) -> None:

        _symlink_or_skip(spec_project / "src" / "main.py", spec_project / "src" / "alias.py")
        dst = spec_project.parent / "dst"
        AdditionalIncludes._copy(
            spec_project / "src",
            dst,
            ignore_file=ComponentIgnoreFile(spec_project / "src"),
            boundary=(spec_project / "src").resolve(),
        )
        assert (dst / "alias.py").read_text() == "print('hi')"

    def test_build_code_rejects_include_with_escaping_symlink(self, spec_project: Path) -> None:
        shared = spec_project / "shared"
        shared.mkdir()
        spec = spec_project / "component.yml"
        spec.write_text(
            "type: command\nname: c\ncommand: echo hi\ncode: ./src\nadditional_includes:\n  - ./shared\n"
            "environment: azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1\n"
        )
        component = load_component(spec)
        _symlink_or_skip(spec_project.parent / "outside" / "secret.txt", shared / "leak.txt")
        with pytest.raises(LocalPathContainmentError):
            with component._build_code():
                pass


_ENV = "azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1"


@pytest.fixture
def git_project(spec_project: Path) -> Path:
    """``spec_project`` as a git repository with a nested ``a/b`` spec dir, an ``a/shared`` folder and an
    ``a/b/lnk`` symlink to the outside folder."""
    (spec_project / ".git").mkdir()
    (spec_project / "a" / "b").mkdir(parents=True)
    (spec_project / "a" / "shared").mkdir()
    (spec_project / "a" / "shared" / "data.txt").write_text("data")
    _symlink_or_skip(spec_project.parent / "outside", spec_project / "a" / "b" / "lnk")
    return spec_project


def _pipeline_with_top_level_input(path_value: str) -> str:
    return (
        f"type: pipeline\ninputs:\n  x:\n    type: uri_folder\n    path: {path_value}\n"
        f"jobs:\n  a:\n    type: command\n    command: echo ${{{{inputs.i}}}}\n    environment: {_ENV}\n"
        "    inputs:\n      i: ${{parent.inputs.x}}\n"
    )


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestJobInputBasePath:
    def test_pipeline_top_level_input_resolved_against_spec_dir(self, git_project: Path) -> None:
        spec = git_project / "a" / "b" / "pipeline.yml"
        spec.write_text(_pipeline_with_top_level_input("../shared"))
        job = load_job(spec)
        assert job._spec_root == git_project.resolve()
        assert job.component._spec_root == git_project.resolve()

        spec.write_text(_pipeline_with_top_level_input("./lnk"))
        with pytest.raises(LocalPathContainmentError, match="inputs"):
            load_job(spec)

    @pytest.mark.parametrize("path_value,allowed", [("../shared", True), ("./lnk", False)])
    def test_nested_pipeline_component_node_input(self, git_project: Path, path_value: str, allowed: bool) -> None:
        (git_project / "a" / "b" / "pc.yml").write_text(
            f"type: pipeline\nname: pc\njobs:\n  n:\n    type: command\n    command: echo ${{{{inputs.i}}}}\n"
            f"    environment: {_ENV}\n    inputs:\n      i:\n        type: uri_folder\n        path: {path_value}\n"
        )
        spec = git_project / "pipeline.yml"
        spec.write_text("type: pipeline\njobs:\n  p:\n    type: pipeline\n    component: ./a/b/pc.yml\n")
        if allowed:
            component = load_job(spec).jobs["p"].component
            assert component._spec_root == git_project.resolve()
        else:
            with pytest.raises(LocalPathContainmentError, match="inputs"):
                load_job(spec)

    def test_python_constructed_job_has_no_spec_root(self, spec_project: Path) -> None:
        from azure.ai.ml import command

        job = command(command="echo hi", environment=_ENV, inputs={"x": Input(type="uri_folder", path="../outside")})
        assert getattr(job, "_spec_root", None) is None

    @pytest.mark.parametrize("path_value", ["./lnk", "{outside}"])
    def test_submit_rejects_input_outside_captured_root(self, git_project: Path, path_value: str) -> None:
        from azure.ai.ml.operations._job_operations import JobOperations

        path_value = path_value.format(outside=(git_project.parent / "outside").resolve().as_posix())
        entry = Input(type="uri_folder", path=path_value)
        with patch("azure.ai.ml.operations._job_operations._upload_and_generate_remote_uri") as upload:
            with pytest.raises(LocalPathContainmentError, match="inputs"):
                JobOperations._resolve_job_input(
                    MagicMock(), entry, str(git_project / "a" / "b"), spec_root=git_project.resolve()
                )
            upload.assert_not_called()

    def test_submit_uploads_input_inside_captured_root(
        self, git_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from azure.ai.ml.operations._job_operations import JobOperations

        with patch(
            "azure.ai.ml.operations._job_operations._upload_and_generate_remote_uri", return_value="azureml://x"
        ) as upload:
            JobOperations._resolve_job_input(
                MagicMock(),
                Input(type="uri_folder", path="../shared"),
                str(git_project / "a" / "b"),
                spec_root=git_project.resolve(),
            )
            # entities not loaded from a spec file, or the opt-in, skip the check
            JobOperations._resolve_job_input(
                MagicMock(), Input(type="uri_folder", path="./lnk"), str(git_project / "a" / "b")
            )
            monkeypatch.setenv(ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, "true")
            JobOperations._resolve_job_input(
                MagicMock(),
                Input(type="uri_folder", path="./lnk"),
                str(git_project / "a" / "b"),
                spec_root=git_project.resolve(),
            )
        assert upload.call_count == 3


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestYamlFileReferenceContainment:
    @pytest.mark.parametrize("env_ref", ["file:../outside/env.yml", "file:{outside}/env.yml"])
    def test_file_prefixed_yaml_outside_root_rejected(self, spec_project: Path, env_ref: str) -> None:
        outside = spec_project.parent / "outside"
        (outside / "env.yml").write_text("image: mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04\n")
        env_ref = env_ref.format(outside=outside.resolve().as_posix())
        spec = spec_project / "job.yml"
        spec.write_text(f"type: command\ncommand: echo hi\nenvironment: {env_ref}\n")
        with pytest.raises(LocalPathContainmentError, match="'file'"):
            load_job(spec)

    def test_file_prefixed_yaml_inside_root_allowed(self, spec_project: Path) -> None:
        (spec_project / "env.yml").write_text("image: mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04\n")
        spec = spec_project / "job.yml"
        spec.write_text("type: command\ncommand: echo hi\nenvironment: file:./env.yml\n")
        assert load_job(spec).environment.image == "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04"


def _write_internal_component(project: Path, environment: str) -> Path:
    spec = project / "component.yml"
    spec.write_text(
        "$schema: https://componentsdk.azureedge.net/jsonschema/CommandComponent.json\n"
        "name: c\nversion: 0.0.1\ntype: CommandComponent\ninputs: {}\noutputs: {}\ncommand: echo hi\n"
        f"environment:\n{environment}"
    )
    return spec


@pytest.mark.unittest
@pytest.mark.core_sdk_test
@pytest.mark.usefixtures("enable_internal_components")
class TestInternalEnvironmentContainment:
    @pytest.mark.parametrize(
        "environment",
        [
            "  conda:\n    pip_requirements_file: ../outside/secret.txt\n",
            "  conda:\n    conda_dependencies_file: {outside}/secret.txt\n",
            "  docker:\n    build:\n      dockerfile: file:../outside/secret.txt\n",
        ],
    )
    def test_dependency_file_outside_root_rejected(self, spec_project: Path, environment: str) -> None:
        environment = environment.format(outside=(spec_project.parent / "outside").resolve().as_posix())
        with pytest.raises(LocalPathContainmentError, match="environment"):
            load_component(_write_internal_component(spec_project, environment))

    def test_dependency_file_in_repo_allowed(self, spec_project: Path) -> None:
        (spec_project.parent / ".git").mkdir()
        (spec_project.parent / "outside" / "requirements.txt").write_text("numpy\n")
        component = load_component(
            _write_internal_component(
                spec_project, "  conda:\n    pip_requirements_file: ../outside/requirements.txt\n"
            )
        )
        with component._build_code():
            pass
        assert component.environment.conda["conda_dependencies"]["dependencies"][1] == {"pip": ["numpy"]}

    def test_inline_dockerfile_unaffected(self, spec_project: Path) -> None:
        load_component(
            _write_internal_component(spec_project, "  docker:\n    build:\n      dockerfile: FROM ubuntu\n")
        )

    def test_resolve_confined_to_allowed_root(self, spec_project: Path) -> None:
        from azure.ai.ml._internal.entities.environment import InternalEnvironment

        environment = InternalEnvironment(conda={"pip_requirements_file": "../outside/secret.txt"})
        with pytest.raises(LocalPathContainmentError):
            environment.resolve(spec_project, allowed_roots=[("spec root directory", spec_project)])
        # a None root doesn't allow everything
        with pytest.raises(LocalPathContainmentError):
            environment.resolve(spec_project, allowed_roots=[("spec root directory", spec_project), ("other", None)])
        # python-constructed environments keep the previous behavior
        InternalEnvironment(conda={"pip_requirements_file": "../outside/secret.txt"}).resolve(spec_project)

    def test_dependency_file_in_spec_root_allowed_with_additional_includes(self, spec_project: Path) -> None:
        (spec_project / "shared").mkdir()
        (spec_project / "reqs").mkdir()
        requirements = (spec_project / "reqs" / "requirements.txt").resolve()
        requirements.write_text("numpy\n")
        spec = _write_internal_component(
            spec_project, f"  conda:\n    pip_requirements_file: {requirements.as_posix()}\n"
        )
        (spec_project / "component.additional_includes").write_text("./shared\n")
        component = load_component(spec)
        with component._build_code():
            pass
        assert component.environment.conda["conda_dependencies"]["dependencies"][1] == {"pip": ["numpy"]}

    def test_dependency_file_outside_enforced_roots_rejected_on_build(self, spec_project: Path) -> None:
        (spec_project / "shared").mkdir()
        spec = _write_internal_component(spec_project, "  conda:\n    pip_requirements_file: requirements.txt\n")
        (spec_project / "requirements.txt").write_text("numpy\n")
        (spec_project / "component.additional_includes").write_text("./shared\n")
        component = load_component(spec)
        outside = (spec_project.parent / "outside" / "secret.txt").resolve()
        component.environment.conda = {"pip_requirements_file": outside.as_posix()}
        with pytest.raises(LocalPathContainmentError) as e:
            with component._build_code():
                pass
        message = e.value.message
        assert f"the spec root directory '{spec_project.resolve().as_posix()}'" in message
        assert "the merged code directory '" in message
        assert "outside of the spec root directory" not in message


def _write_flow_run(project: Path, additional_include: str) -> Path:
    flow_dir = project / "flow"
    flow_dir.mkdir(exist_ok=True)
    (flow_dir / "flow.dag.yaml").write_text(
        f"inputs: {{}}\noutputs: {{}}\nnodes: []\nadditional_includes:\n  - {additional_include}\n"
    )
    spec = project / "run.yaml"
    spec.write_text("$schema: https://azuremlschemas.azureedge.net/promptflow/latest/Run.schema.json\nflow: ./flow\n")
    return spec


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestFlowAndCopyAdditionalIncludesContainment:
    def test_flow_run_additional_include_escape_rejected(self, spec_project: Path) -> None:
        with pytest.raises(LocalPathContainmentError, match="additional_includes"):
            load_component(_write_flow_run(spec_project, "../../outside"))

    def test_flow_run_additional_include_in_root_allowed(self, spec_project: Path) -> None:
        component = load_component(_write_flow_run(spec_project, "../src"))
        assert component.additional_includes == ["../src"]

    def test_flow_run_additional_include_escape_opt_in(
        self, spec_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(ALLOW_EXTERNAL_ARTIFACT_PATHS_ENV_VAR, "true")
        load_component(_write_flow_run(spec_project, "../../outside"))

    def test_merge_checks_include_against_captured_spec_root(self, spec_project: Path) -> None:
        spec = spec_project / "component.yml"
        spec.write_text(
            "type: command\nname: c\ncommand: echo hi\ncode: ./src\nadditional_includes:\n  - ./src\n"
            f"environment: {_ENV}\n"
        )
        component = load_component(spec)
        # includes changed after loading are checked against the spec root captured on load
        component.additional_includes = ["../outside"]
        with pytest.raises(LocalPathContainmentError, match="additional_includes"):
            with component._build_code():
                pass

    def test_merge_without_spec_root_unchecked(self, spec_project: Path) -> None:
        includes = AdditionalIncludes(origin_code_value=None, base_path=spec_project, configs=["../outside"])
        with includes.merge_local_code_and_additional_includes() as merged:
            assert (merged / "outside" / "secret.txt").is_file()


@pytest.mark.unittest
@pytest.mark.core_sdk_test
class TestUploadIgnoreFile:
    def test_spec_dir_amlignore_not_applied_to_subfolder(self, spec_project: Path) -> None:
        (spec_project / ".amlignore").write_text("src/main.py\n")
        code = load_code(_write_code_spec(spec_project, "./src"))
        assert not code._ignore_file.is_file_excluded(spec_project / "src" / "main.py")
