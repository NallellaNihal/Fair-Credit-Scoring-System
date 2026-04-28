import torch

# Load saved weights
state_dict = torch.load("emoo_credit_model.pth", map_location="cpu")

with open("emoo_credit_model.txt", "w") as f:
    for layer_name, weights in state_dict.items():
        f.write(f"{layer_name}\n")
        f.write(str(weights.numpy()))
        f.write("\n\n")

print("Saved as emoo_credit_model.txt")