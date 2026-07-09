
import torch
import torch.nn as nn
import numpy as np
from sklearn.impute import SimpleImputer



class PolicyNetwork(nn.Module):
    def __init__(self, state_dim=10, action_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Sigmoid()  # Output between 0 and 1
        )
    
    def forward(self, state):
        return self.net(state)



def load_bc_model(model_path):
    model = PolicyNetwork()
    checkpoint = torch.load(model_path, map_location="cpu")
    model.eval()
    return model


def predict_drug_actions(model, lab_values):
    # Convert to numpy array
    lab_values = np.array(lab_values).reshape(1, -1)
    
    # Handle missing values
    imputer = SimpleImputer(strategy="median")
    lab_values = imputer.fit_transform(lab_values)
    
    # Convert to tensor
    state_tensor = torch.FloatTensor(lab_values)
    
    # Get predictions
    with torch.no_grad():
        action_probs = model(state_tensor).numpy()[0]
    
    drug_names = ["vasopressor", "antibiotic", "iv_fluid", "sedative", "diuretic", "insulin"]
    
    return action_probs, drug_names


# Load model
model = load_bc_model(r"D:\Semester IV projects\Pharmaco\dataset_files\bc_model.pt")

lab_values = [
    1.2,      # creatinine
    2.0,      # lactate
    12.5,     # wbc
    138,      # sodium
    4.2,      # potassium
    9.5,      # hemoglobin
    150,      # platelets
    24,       # bicarbonate
    140,      # glucose
    25        # bun
]

print("Patient's Lab Values:")
print(f"  Creatinine: {lab_values[0]}")
print(f"  Lactate: {lab_values[1]}")
print(f"  WBC: {lab_values[2]}")
print(f"  Sodium: {lab_values[3]}")
print(f"  Potassium: {lab_values[4]}")
print(f"  Hemoglobin: {lab_values[5]}")
print(f"  Platelets: {lab_values[6]}")
print(f"  Bicarbonate: {lab_values[7]}")
print(f"  Glucose: {lab_values[8]}")
print(f"  BUN: {lab_values[9]}")

action_probs, drug_names = predict_drug_actions(model, lab_values)

print("Recommended Drug Action:")

for drug, prob in zip(drug_names, action_probs):
    print(f"  {drug} : {prob} ")

