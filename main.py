from src.train import train_keras_model, train_pytorch_model, train_pytorch_model2
from src.evaluate import evaluate_keras_model, evaluate_pytorch_model, evaluate_pytorch_model_customcnn

import argparse
"""
def main():
    parser = argparse.ArgumentParser(description="Breast Cancer Detection")
    parser.add_argument('--mode', type=str, required=True, choices=["train", "evaluate"], help="Mode: train or evaluate")
    parser.add_argument('--framework', type=str, required=True, choices=["keras", "pytorch"], help="Framework to use")
    parser.add_argument('--random_erasing', action='store_true', help='Use Random Erasing augmentation')

    args = parser.parse_args()

    if args.mode == "train":
        if args.framework == "keras":
            train_keras_model()
        else:
            train_pytorch_model2(use_random_erasing=args.random_erasing)
    elif args.mode == "evaluate":
        if args.framework == "keras":
            evaluate_keras_model()
        else:
            evaluate_pytorch_model()

if __name__ == "__main__":
    main()
"""

def main():
    parser = argparse.ArgumentParser(description="Breast Cancer Detection")
    parser.add_argument('--mode', type=str, required=True, choices=["train", "evaluate"], help="Mode: train or evaluate")
    parser.add_argument('--framework', type=str, required=True, choices=["keras", "pytorch"], help="Framework to use")
    parser.add_argument('--model', type=str, choices=["ourcnn", "customcnn"], default="ourcnn", help="Model to use with PyTorch")
    parser.add_argument('--random_erasing', action='store_true', help='Use Random Erasing augmentation')

    args = parser.parse_args()

    if args.mode == "train":
        if args.framework == "keras":
            train_keras_model()
        else:
            if args.model == "ourcnn":
                train_pytorch_model(use_random_erasing=args.random_erasing)
            else:
                train_pytorch_model2(use_random_erasing=args.random_erasing)
    elif args.mode == "evaluate":
        if args.framework == "keras":
            evaluate_keras_model()
        else:
            evaluate_pytorch_model()
    elif args.mode == "evaluate":
        if args.framework == "keras":
            evaluate_keras_model()
        else:
            if args.model == "ourcnn":
                evaluate_pytorch_model()
            else:
                evaluate_pytorch_model_customcnn()


if __name__ == "__main__":
    main()