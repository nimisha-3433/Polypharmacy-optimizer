# PharmaDoc: Offline Reinforcement Learning for ICU Polypharmacy 

## 1. A Brief of the Project

PharmaDoc is an algorithmic framework that models patient treatment as a Markov Decision Process. Instead of relying on a live environment (which is impossible and unethical for training with real patients), the model learns strictly from a fixed, offline dataset of past clinical decisions.

The system takes in a patient's current state—represented by 10 continuous lab test features—and predicts the optimal multi-label action vector across 6 major categories of ICU drugs: vasopressors, antibiotics, IV fluids, sedatives, diuretics, and insulin. To handle the inherent risks of offline RL (like overestimating the value of actions no clinician ever took), I implemented a mix of tree-based and conservative deep learning architectures.



## 2. Prerequisites & Libraries
* **Python 3.8+**
* `pandas` & `numpy` (for data manipulation and handling state-action matrices).


* `scikit-learn` (for imputation, scaling, baseline RandomForest/GradientBoosting models, and our Fitted Q-Iteration trees).


* `torch` (PyTorch is the backbone for the Deep Learning models: Behavior Cloning and Conservative Q-Learning).


* `matplotlib` (for generating visual analytics and dataset dashboards).



## 3. Dataset Used

The primary dataset driving this project is "rl_transitions.csv". This file contains structured, step-by-step patient trajectories extracted from ICU records.

Every row in the dataset represents a single clinical timestep and includes:

* **10 State Features (Labs):** Creatinine, lactate, WBC, sodium, potassium, hemoglobin, platelets, bicarbonate, glucose, and BUN.


* **6 Action Flags (Drugs):** Binary indicators for whether the patient received vasopressors, antibiotics, IV fluids, sedatives, diuretics, or insulin during that timestep.


* **Outcomes:** Reward signals based on patient stability, flags indicating if the trajectory is done, and mortality markers.



---

## 4. Methodology Followed

Because training an RL agent on static data can lead to massive hallucinations, I broke the methodology into a progression of increasingly safe architectures:

1. **Baseline Supervised Learning:** Before jumping into RL, I built `RandomForest` and `GradientBoosting` classification pipelines to predict negative clinical outcomes based on current states and actions. This helped establish a performance floor and allowed me to extract the most critical features dictating patient survival.


2. **Behavior Cloning (BC):** I trained a standard PyTorch Multi-Layer Perceptron (MLP) using `BCEWithLogitsLoss` to simply mimic what the human clinicians did in the dataset.


3. **Fitted Q-Iteration (FQI):** I implemented a tree-based offline RL algorithm using Scikit-Learn's `ExtraTreesRegressor`. This model iteratively updates the Q-values of state-action pairs using the Bellman equation.


4. **Conservative Q-Learning (CQL):** To prevent the model from recommending dangerous, out-of-distribution drug combinations, I built a deep Q-network in PyTorch that explicitly penalizes the Q-values of actions not present in the dataset.


5. **Real-Time Inference:** Finally, I wrote a lightweight script (`predict_drug_actions.py`) that ingests a new patient's lab vector, handles any missing values via median imputation, and outputs the recommended probability for each of the 6 drugs.




## 5. Results

The project yielded a highly conservative, clinically aligned dosing policy.

* **Feature Importance:** By analyzing the baseline supervised models, I extracted the weights of the driving variables and saved them in "feature_importances_2.csv". This file shows exactly which lab values heavily influence the necessity of specific interventions.
* **Data Distribution & Stability:** I generated a comprehensive visual dashboard, saved as "pharmadoc_overview.png". This dashboard highlights the ICU length of stay distributions, reward sparsity, and the base usage rates of each drug category (e.g., showing how frequently IV fluids are used compared to vasopressors).
* **Policy Agreement:** The final Conservative Q-Learning (CQL) model managed to strongly align with the baseline clinician behavior while optimizing for long-term patient reward. It successfully learned to avoid recommending aggressive interventions when lab values (like lactate and creatinine) indicated stable conditions.
