"""Command line interface (CLI) of the MLOps project.

The interface is built with Click and interacts with the image processing
logic: it can predict the class of an image, resize it or convert it to
grayscale. Run it from the project root, for example:

    uv run python -m cli.cli --help
    uv run python -m cli.cli predict perro.jpg
"""

import click

from mylib.imaging import (
    CLASS_NAMES,
    convert_to_grayscale,
    load_image_from_path,
    predict_class,
    resize_image,
)


@click.group()
def cli() -> None:
    """Image classification CLI: predict, resize and grayscale commands."""


@cli.command()
@click.argument("file", type=click.Path(exists=True))
def predict(file: str) -> None:
    """Predict (randomly) the class of the image in FILE.

    Example: uv run python -m cli.cli predict perro.jpg
    """
    image = load_image_from_path(file)
    click.echo(f"Predicted class: {predict_class(image)}")


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--width", type=int, required=True, help="Width of the resulting image.")
@click.option("--height", type=int, required=True, help="Height of the resulting image.")
@click.option("--output", required=True, help="Path where the resized image is saved.")
def resize(file: str, width: int, height: int, output: str) -> None:
    """Resize the image in FILE to the given --width and --height.

    Example: uv run python -m cli.cli resize perro.jpg --width 50 --height 50 --output small.jpg
    """
    image = load_image_from_path(file)
    try:
        resized = resize_image(image, width, height)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    resized.save(output)
    click.echo(f"Saved resized image to {output}")


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--output", required=True, help="Path where the grayscale image is saved.")
def grayscale(file: str, output: str) -> None:
    """Convert the image in FILE to grayscale.

    Example: uv run python -m cli.cli grayscale perro.jpg --output gray.jpg
    """
    image = load_image_from_path(file)
    convert_to_grayscale(image).save(output)
    click.echo(f"Saved grayscale image to {output}")


@cli.command()
def classes() -> None:
    """List the class names the predictor can choose from."""
    click.echo(", ".join(CLASS_NAMES))


if __name__ == "__main__":
    cli()  # pragma: no cover
