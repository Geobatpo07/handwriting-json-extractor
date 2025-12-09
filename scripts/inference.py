"""
Command-line inference script
"""
import argparse
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from handwriting_extractor.pipeline import FormExtractionPipeline


def main():
    parser = argparse.ArgumentParser(description="Extract data from handwritten forms")

    parser.add_argument("--image", type=str, required=True, help="Path to input form image")

    parser.add_argument("--output", type=str, required=True, help="Path to output JSON file")

    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--visualize", type=str, default=None, help="Path to save visualization (optional)"
    )

    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "yaml"],
        default="json",
        help="Output format",
    )

    args = parser.parse_args()

    # Initialize pipeline
    print(f"Loading pipeline with config: {args.config}")
    pipeline = FormExtractionPipeline(args.config)

    # Process image
    print(f"Processing image: {args.image}")
    result = pipeline.process(args.image)

    # Save result
    print(f"Saving result to: {args.output}")
    if args.format == "json":
        pipeline.json_builder.export_json(result, args.output)
    else:
        pipeline.json_builder.export_yaml(result, args.output)

    # Visualize if requested
    if args.visualize:
        print(f"Saving visualization to: {args.visualize}")
        pipeline.visualize_results(args.image, args.visualize)

    # Print summary
    print("\n=== Extraction Summary ===")
    print(f"Form ID: {result.form_id}")
    print(f"Confidence: {result.confidence_score:.2f}")
    print(f"Processing Time: {result.processing_time_ms:.0f}ms")
    print(f"Fields Extracted: {len(result.fields)}")
    print("\nExtracted Fields:")
    for field_name, field in result.fields.items():
        print(f"  - {field_name}: {field.value} (confidence: {field.confidence:.2f})")


if __name__ == "__main__":
    main()
