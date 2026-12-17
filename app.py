"""HuggingFace Spaces / standalone entrypoint for the Nuxel v1.0 Interactive Playground."""

from nuxel.playground import build_app

demo = build_app()

if __name__ == "__main__":
    demo.launch()
