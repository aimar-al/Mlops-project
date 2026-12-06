"""Command line interface (CLI) of the MLOps project."""

import click

from mylib.imaging import (
    PetClassifier,
    convert_to_grayscale,
    load_image_from_path,
    load_labels,
    resize_image,
)


@click.group()
def cli() -> None:
    """Image classification CLI: predict, resize and grayscale commands."""


@cli.command()
@click.argument("file", type=click.Path(exists=True))
def predict(file: str) -> None:
    """Predict the class of the image in FILE using the ONNX model."""
    image = load_image_from_path(file)
    classifier = PetClassifier()
    click.echo(f"Predicted class: {classifier.predict(image)}")


@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--width", type=int, required=True, help="Width of the resulting image.")
@click.option("--height", type=int, required=True, help="Height of the resulting image.")
@click.option("--output", required=True, help="Path where the resized image is saved.")
def resize(file: str, width: int, height: int, output: str) -> None:
    """Resize the image in FILE to the given --width and --height."""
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
    """Convert the image in FILE to grayscale."""
    image = load_image_from_path(file)
    convert_to_grayscale(image).save(output)
    click.echo(f"Saved grayscale image to {output}")


@cli.command()
def classes() -> None:
    """List the class names the ONNX classifier can predict."""
    click.echo(", ".join(load_labels()))


if __name__ == "__main__":
    cli()  # pragma: no cover
