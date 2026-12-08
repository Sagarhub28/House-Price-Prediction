from src.model_training import train
from src.evaluation import create_evaluation_outputs
if __name__ == "__main__":
    results, best, metadata = train()
    print(f"Selected model: {best}")
    for name, metrics in results.items():
        print(name, metrics)
    print("\nFeature importance:")
    print(create_evaluation_outputs().to_string(index=False))
