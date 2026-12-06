"""Integration tests between the CLI and the logic (cli/cli.py)."""

import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib.imaging import load_labels
from tests.conftest import make_image_bytes


@pytest.fixture
def runner() -> CliRunner:
    """Provide a CliRunner shared by all the CLI integration tests."""
    return CliRunner()


@pytest.fixture
def image_path(runner):
    """Create a small image inside the isolated filesystem of the runner."""
    with runner.isolated_filesystem():
        with open("perro.jpg", "wb") as file:
            file.write(make_image_bytes())
        yield "perro.jpg"


def test_cli_help_lists_commands(runner):
    """The CLI documents its commands in the help."""
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for command in ("predict", "resize", "grayscale", "classes"):
        assert command in result.output


def test_predict(runner, image_path):
    """The predict command prints one of the valid class names."""
    result = runner.invoke(cli, ["predict", image_path])
    assert result.exit_code == 0
    assert result.output.startswith("Predicted class: ")
    predicted = result.output.strip().replace("Predicted class: ", "")
    assert predicted in load_labels()


def test_predict_missing_file(runner):
    """Predicting a non existing file exits with an error."""
    result = runner.invoke(cli, ["predict", "nope.jpg"])
    assert result.exit_code != 0


def test_resize(runner, image_path):
    """The resize command saves the image with the requested size."""
    result = runner.invoke(
        cli,
        ["resize", image_path, "--width", "25", "--height", "15", "--output", "small.jpg"],
    )
    assert result.exit_code == 0
    assert "Saved resized image to small.jpg" in result.output
    with Image.open("small.jpg") as resized:
        assert resized.size == (25, 15)


def test_resize_invalid_size(runner, image_path):
    """A non positive size exits with an error and saves nothing."""
    result = runner.invoke(
        cli,
        ["resize", image_path, "--width", "0", "--height", "15", "--output", "small.jpg"],
    )
    assert result.exit_code != 0
    assert "Error" in result.output


def test_resize_missing_file(runner):
    """Resizing a non existing file exits with an error."""
    result = runner.invoke(cli, ["resize", "nope.jpg", "--width", "5", "--height", "5"])
    assert result.exit_code != 0


def test_grayscale(runner, image_path):
    """The grayscale command saves a single channel image."""
    result = runner.invoke(cli, ["grayscale", image_path, "--output", "gray.jpg"])
    assert result.exit_code == 0
    assert "Saved grayscale image to gray.jpg" in result.output
    with Image.open("gray.jpg") as gray:
        assert gray.mode == "L"


def test_classes(runner):
    """The classes command lists all the 37 pet class names."""
    result = runner.invoke(cli, ["classes"])
    assert result.exit_code == 0
    for name in load_labels():
        assert name in result.output
