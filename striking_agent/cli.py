import argparse
import json
from .pipeline import analyze_video


def main():
    parser = argparse.ArgumentParser(
        description="Analyze a striking video with a 2-stage Gemini-powered agent."
    )
    parser.add_argument(
        "video_path",
        help="Path to the local video file (e.g. data/videos/clip.mp4)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print the JSON output.",
    )
    args = parser.parse_args()

    result = analyze_video(args.video_path)

    if args.pretty:
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
