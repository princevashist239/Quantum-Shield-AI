import sys

from backend.inference import DeepShieldInference


def main():

    if len(sys.argv) != 2:

        print(
            "Usage: python backend/predict.py image.jpg"
        )

        return

    image_path = sys.argv[1]

    detector = DeepShieldInference()

    result = detector.predict(
        image_path
    )

    print(result)


if __name__ == "__main__":

    main()