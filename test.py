import os, csv, shutil
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
import timm

# ---------------- CONFIG ----------------
DATASET_DIR = "data_clean"   # 🔥 main dataset folder
FEEDBACK_THRESHOLD = 20         # retrain after these many new images

# ---------------- ArcFace ----------------
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.30):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emb, labels=None):
        emb = nn.functional.normalize(emb)
        W = nn.functional.normalize(self.weight)
        cosine = nn.functional.linear(emb, W)
        return cosine * self.s


# ---------------- Load Model ----------------
def load_model_and_mapping(ckpt_path):

    ckpt = torch.load(ckpt_path, map_location="cpu")

    cfg = ckpt["cfg"]
    c2i = ckpt["class_to_idx"]
    i2c = {v: k for k, v in c2i.items()}

    backbone = timm.create_model(
        cfg["model_name"],
        pretrained=False,
        num_classes=0,
        global_pool="avg"
    )

    embed_dim = backbone.num_features
    bn = nn.BatchNorm1d(embed_dim)
    drop = nn.Dropout(0.2)

    head = ArcMarginProduct(embed_dim, len(c2i))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.bn = bn
            self.drop = drop
            self.head = head

        def forward(self, x):
            f = self.backbone(x)
            f = self.drop(self.bn(f))
            return self.head(f)

    model = Net()
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    return model, cfg, i2c


# ---------------- Transform ----------------
def build_transform(img_size):
    return T.Compose([
        T.Resize(int(img_size * 1.05)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
    ])


# ---------------- Load CSV ----------------
def load_properties_csv(csv_path):

    properties = {}

    if not os.path.exists(csv_path):
        print(" CSV file not found!")
        return properties

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            plant = row["plant_name"].strip().lower()

            properties[plant] = {
                "scientific_name": row["scientific_name"].strip(),
                "medicinal_uses": row["medicinal_uses"].strip(),
                "edible_uses": row["edible_uses"].strip(),
                "key_properties": row["key_properties"].strip()
            }

    return properties


# ---------------- Class List ----------------
CLASS_NAMES = [
    "aloevera","amla","amrutaballi","arali","ashoka","ashwagandha",
    "avacado","bamboo","basale","betel","betel nut","brahmi",
    "castor","curry leaf","doddapatre","ekka","ganike","gauva",
    "geranium","henna","hibiscus","honge","insulin","jasmine",
    "lemon","lemongrass","mango","mint","nagadali","nithyapushpa",
    "nooni","pappaya","pepper","rose","sapota","tulasi","woodsorel"
]


# ---------------- Feedback System ----------------
def collect_feedback(image_path, predicted_class):

    print(f"\n Predicted: {predicted_class}")

    ans = input("Is prediction correct? (y/n): ").strip().lower()

    if ans == "y":
        print(" Correct prediction!")
        return False

    elif ans == "n":

        print("\n Which leaf do you think it is?\n")

        for i, name in enumerate(CLASS_NAMES):
            print(f"{i+1}. {name}")

        try:
            choice = int(input("\nEnter number: "))

            if choice < 1 or choice > len(CLASS_NAMES):
                print("Invalid choice!")
                return False

            correct_class = CLASS_NAMES[choice - 1]

        except:
            print("Invalid input!")
            return False

        # 🔥 Save directly into dataset_clean
        save_dir = os.path.join(DATASET_DIR, correct_class)

        if not os.path.exists(save_dir):
            print(f" Folder '{correct_class}' not found in dataset!")
            return False

        img_name = os.path.basename(image_path)

        # avoid overwrite
        base, ext = os.path.splitext(img_name)
        counter = 1
        save_path = os.path.join(save_dir, img_name)

        while os.path.exists(save_path):
            save_path = os.path.join(save_dir, f"{base}_{counter}{ext}")
            counter += 1

        shutil.copy(image_path, save_path)

        print(f" Saved into dataset: {correct_class}")

        return True

    else:
        print("Invalid input. Skipping...")
        return False


# ---------------- Retraining Reminder ----------------
def check_retraining(new_data_count):

    print(f"\n New images added this session: {new_data_count}")

    if new_data_count >= FEEDBACK_THRESHOLD:
        print(" Enough new data collected! Run training again.")


# ---------------- Prediction ----------------
def predict_leaf(ckpt_path, img_path, csv_path):

    model, cfg, i2c = load_model_and_mapping(ckpt_path)

    transform = build_transform(cfg["img_size"])
    props = load_properties_csv(csv_path)

    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    values, indices = probs.topk(3)

    predictions = [(i2c[int(i)], float(v)) for v,i in zip(values, indices)]

    best_class = predictions[0][0]
    best_class_clean = best_class.strip().lower()

    plant_info = props.get(best_class_clean, None)

    return predictions, best_class, plant_info


# ---------------- Main ----------------
if __name__ == "__main__":

    CKPT = "outputs_cpu_arcface/best_cpu_arcface.pth"
    IMG = "WhatsApp Image 2026-03-12 at 18.19.38.jpeg"   
    CSV = "Leaf_Feature.csv"

    new_data_count = 0

    preds, plant, info = predict_leaf(CKPT, IMG, CSV)

    print("\n Top Predictions:")
    for cls, conf in preds:
        print(f"{cls} : {conf:.3f}")

    print("\n Plant Detected:", plant)

    if info:
        print("\n Scientific Name:", info["scientific_name"])
        print(" Medicinal Uses:", info["medicinal_uses"])
        print(" Edible Uses:", info["edible_uses"])
        print(" Key Properties:", info["key_properties"])
    else:
        print("\n No medicinal data found.")

    # ---------------- Feedback ----------------
    added = collect_feedback(IMG, plant)

    if added:
        new_data_count += 1

    # ---------------- Retraining Check ----------------
    check_retraining(new_data_count)