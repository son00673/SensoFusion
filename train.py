"""Train all SenseFusion models and save them to models/sensefusion.joblib."""
from sensefusion.models import save, train

if __name__ == "__main__":
    print("Training SenseFusion models ...")
    m = train()
    print("Saved to", save(m))
