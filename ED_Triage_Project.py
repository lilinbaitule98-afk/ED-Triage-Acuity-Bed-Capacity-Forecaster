
import os
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import h5py

from numba import njit, vectorize, float64
import statsmodels.api as sm
import statsmodels.formula.api as smf

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"
REPORTS = BASE / "reports"

for folder in [DATA, OUTPUT, REPORTS]:
    folder.mkdir(exist_ok=True)

np.random.seed(42)


# UNIT I: OOP, FILE HANDLING AND PANDAS

class AcuityOverflowError(Exception):
    pass


class PatientArrival:
    def __init__(self, patient_id, age, acuity, arrival_hour, ambulance):
        self.patient_id = patient_id
        self.age = age
        self.acuity = acuity
        self.arrival_hour = arrival_hour
        self.ambulance = ambulance


class WardBed:
    def __init__(self, bed_id):
        self.bed_id = bed_id
        self.patient = None

    def admit(self, patient):
        if self.patient is not None:
            raise AcuityOverflowError("Bed is already occupied")
        self.patient = patient

    def discharge(self):
        self.patient = None


class TriageNurse:
    def __init__(self, nurse_name):
        self.nurse_name = nurse_name

    def assess(self, patient):
        if patient.acuity not in [1, 2, 3, 4, 5]:
            raise AcuityOverflowError("Invalid acuity level")
        return patient.acuity


def generate_patients(n=6000):
    records = []

    for i in range(n):
        year = np.random.choice([2023, 2024, 2025])
        hour = np.random.randint(0, 24)
        acuity = np.random.choice([1, 2, 3, 4, 5],
                                  p=[0.08, 0.17, 0.35, 0.25, 0.15])
        ambulance = np.random.choice([0, 1], p=[0.65, 0.35])
        age = np.random.randint(1, 95)

        door_time = max(1, np.random.normal(35 - acuity * 3, 10))
        boarding = max(0, np.random.normal(30 + acuity * 18, 20))
        los = max(1, np.random.normal(
            2 + acuity * 1.1 + ambulance * 1.5 + boarding / 60, 1
        ))

        records.append({
            "patient_id": i + 1,
            "year": year,
            "age": age,
            "acuity": acuity,
            "arrival_hour": hour,
            "ambulance": ambulance,
            "door_to_doctor": door_time,
            "boarding_delay": boarding,
            "los_hours": los,
            "high_acuity": int(acuity <= 2)
        })

    return pd.DataFrame(records)


nurse = TriageNurse("Nurse A")
bed = WardBed(101)

patients = generate_patients()
patients.to_csv(DATA / "hospital_patients.csv", index=False)

example = PatientArrival(10001, 45, 2, 10, 1)
print("Triage assessment:", nurse.assess(example))

try:
    bed.admit(example)
    bed.admit(example)
except AcuityOverflowError as error:
    print("Bed alert:", error)

patients["acuity_group"] = patients["acuity"].map({
    1: "Critical", 2: "High", 3: "Moderate",
    4: "Low", 5: "Non-Urgent"
})

pandas_report = (
    patients
    .groupby("acuity_group")
    .agg(
        total_patients=("patient_id", "count"),
        average_door_time=("door_to_doctor", "mean"),
        average_boarding=("boarding_delay", "mean"),
        average_los=("los_hours", "mean")
    )
    .reset_index()
)

pandas_report.to_csv(OUTPUT / "triage_report.csv", index=False)
print("\nPANDAS TRIAGE REPORT")
print(pandas_report)


# UNIT II: PATSY, STATSMODELS AND SCIKIT-LEARN

formula = (
    "los_hours ~ "
    "np.sin(2 * np.pi * arrival_hour / 24) + "
    "np.cos(2 * np.pi * arrival_hour / 24) + "
    "C(acuity) + ambulance"
)

glm_model = smf.glm(
    formula=formula,
    data=patients,
    family=sm.families.Gaussian()
).fit()

with open(OUTPUT / "glm_summary.txt", "w") as file:
    file.write(glm_model.summary().as_text())

print("\nGLM MODEL SUMMARY")
print(glm_model.summary())

features = ["age", "arrival_hour", "ambulance", "los_hours"]
X = patients[features]
y = patients["high_acuity"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), features)
])

classifier = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

classifier.fit(X_train, y_train)
predictions = classifier.predict(X_test)

print("\nTRIAGE CLASSIFIER ACCURACY:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

print(classification_report(y_test, predictions))

import joblib
joblib.dump(classifier, OUTPUT / "triage_classifier.pkl")


# UNIT III: NUMPY, BROADCASTING AND NUMBA

@vectorize([float64(float64, float64, float64)], nopython=True)
def erlang_c(arrival_rate, servers, service_rate):
    c = int(servers)

    if c < 1 or arrival_rate <= 0:
        return 0.0

    offered_load = arrival_rate / service_rate

    if offered_load >= c:
        return 1.0

    total = 0.0
    term = 1.0

    for k in range(c):
        if k > 0:
            term *= offered_load / k
        total += term

    term *= offered_load / c
    last = term / (1 - offered_load / c)

    probability_zero = 1.0 / (total + last)
    return last * probability_zero


arrival_rates = np.linspace(2, 15, 24)
staffing_levels = np.arange(2, 15)

shift_arrivals = np.broadcast_to(
    arrival_rates.reshape(24, 1),
    (24, 7)
)

staffing_grid = np.broadcast_to(
    staffing_levels.reshape(1, -1),
    (24, 13)
)

staffing_grid_24x7 = np.broadcast_to(
    staffing_levels[:7].reshape(1, 7),
    (24, 7)
)

staffing_grid_24x13 = staffing_grid

wait_probability = erlang_c(
    shift_arrivals,
    staffing_grid_24x7,
    np.full((24, 7), 4.0)
)

print("\nERLANG-C WAIT PROBABILITY GRID")
print(wait_probability.shape)

c_array = np.array(shift_arrivals, order="C")
f_array = np.array(shift_arrivals, order="F")

print("C-order strides:", c_array.strides)
print("F-order strides:", f_array.strides)

print("Broadcast staffing grid:", staffing_grid_24x13.shape)


# UNIT IV: STRUCTURED ARRAYS, HDF5 AND @NJIT

structured_dtype = np.dtype([
    ("patient_id", "i4"),
    ("year", "i4"),
    ("acuity", "i4"),
    ("arrival_hour", "i4"),
    ("los_hours", "f8"),
    ("boarding_delay", "f8")
])

structured_data = np.empty(len(patients), dtype=structured_dtype)

for column in structured_dtype.names:
    structured_data[column] = patients[column].values

with h5py.File(DATA / "hospital_admissions.h5", "w") as hdf:
    for year in [2023, 2024, 2025]:
        year_data = structured_data[structured_data["year"] == year]
        hdf.create_dataset(
            str(year),
            data=year_data,
            compression="gzip"
        )

print("\nMulti-year admission records saved in HDF5")


@njit
def bed_occupancy_simulator(arrivals, departures, total_beds):
    occupancy = np.zeros(len(arrivals), dtype=np.int32)
    current = 0

    for i in range(len(arrivals)):
        current += arrivals[i]
        current -= departures[i]

        if current < 0:
            current = 0

        if current > total_beds:
            current = total_beds

        occupancy[i] = current

    return occupancy


hourly_arrivals = np.random.poisson(8, 168)
hourly_departures = np.random.poisson(7, 168)

occupancy = bed_occupancy_simulator(
    hourly_arrivals,
    hourly_departures,
    100
)

occupancy_df = pd.DataFrame({
    "hour": np.arange(168),
    "occupancy": occupancy
})

occupancy_df.to_csv(OUTPUT / "bed_occupancy.csv", index=False)

# Shift heatmap
shift_matrix = patients.pivot_table(
    index="arrival_hour",
    columns="year",
    values="patient_id",
    aggfunc="count",
    fill_value=0
)

plt.figure(figsize=(9, 6))
sns.heatmap(shift_matrix, annot=True, fmt="g", cmap="YlOrRd")
plt.title("ED Patient Arrival Shift Heatmap")
plt.xlabel("Year")
plt.ylabel("Arrival Hour")
plt.tight_layout()
plt.savefig(REPORTS / "shift_heatmap.png")
plt.close()

# Violin plot
plt.figure(figsize=(9, 6))
sns.violinplot(data=patients, x="acuity", y="los_hours")
plt.title("Length of Stay by Triage Acuity")
plt.xlabel("Triage Acuity")
plt.ylabel("Length of Stay (Hours)")
plt.tight_layout()
plt.savefig(REPORTS / "los_violin_plot.png")
plt.close()

# Occupancy plot
plt.figure(figsize=(10, 5))
plt.plot(occupancy_df["hour"], occupancy_df["occupancy"])
plt.title("Hourly ED Bed Occupancy")
plt.xlabel("Hour")
plt.ylabel("Occupied Beds")
plt.tight_layout()
plt.savefig(REPORTS / "bed_occupancy.png")
plt.close()


# UNIT V: MULTI-HOSPITAL ADT, PYSPARK AND KERAS

adt = patients[[
    "patient_id", "year", "acuity", "arrival_hour", "los_hours"
]].copy()

adt["hospital"] = np.random.choice(
    ["Hospital A", "Hospital B", "Hospital C"],
    size=len(adt)
)

adt["discharge_hour"] = (
    adt["arrival_hour"] + np.ceil(adt["los_hours"])
) % 24

adt.to_csv(DATA / "multi_hospital_adt.csv", index=False)

# Optional PySpark processing
try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import avg, count

    spark = (
        SparkSession.builder
        .appName("ED-Triage-Forecaster")
        .master("local[*]")
        .getOrCreate()
    )

    spark_df = spark.createDataFrame(adt)

    spark_report = (
        spark_df
        .groupBy("hospital")
        .agg(
            count("patient_id").alias("patient_count"),
            avg("los_hours").alias("average_los")
        )
    )

    print("\nPYSPARK MULTI-HOSPITAL REPORT")
    spark_report.show()

    print("SPARK CATALYST EXECUTION PLAN")
    spark_report.explain()

    spark_report.toPandas().to_csv(
        OUTPUT / "pyspark_hospital_report.csv", index=False
    )

    spark.stop()

except Exception as error:
    print("\nPySpark not available or could not start:", error)


# Operational SLA audit package files
package_dir = BASE / "operational_audit" / "ed_sla_audit"
package_dir.mkdir(parents=True, exist_ok=True)

(BASE / "operational_audit" / "ed_sla_audit" / "__init__.py").write_text(
    "def check_door_time(value, limit=30):\n"
    "    return value <= limit\n"
)

(BASE / "operational_audit" / "setup.py").write_text(
    "from setuptools import setup, find_packages\n"
    "setup(name='ed-sla-audit', version='1.0.0', "
    "packages=find_packages())\n"
)

print("\nSLA audit package source created.")


# Optional TensorFlow/Keras 12-hour sequence forecast
try:
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    hourly_demand = (
        patients.groupby("arrival_hour")
        .size()
        .reindex(range(24), fill_value=0)
        .values.astype(float)
    )

    # Repeat the hourly pattern to create a demonstration sequence
    series = np.tile(hourly_demand, 30).reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    window = 12
    X_seq = []
    y_seq = []

    for i in range(len(scaled) - window):
        X_seq.append(scaled[i:i + window])
        y_seq.append(scaled[i + window])

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, 1)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    model.fit(
        X_seq, y_seq,
        epochs=5,
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )

    model.save(OUTPUT / "ed_surge_forecaster.keras")

    last_window = scaled[-window:].reshape(1, window, 1)
    forecast = []

    for _ in range(12):
        next_value = model.predict(last_window, verbose=0)[0, 0]
        forecast.append(next_value)
        last_window = np.concatenate([
            last_window[:, 1:, :],
            np.array(next_value).reshape(1, 1, 1)
        ], axis=1)

    forecast = scaler.inverse_transform(
        np.array(forecast).reshape(-1, 1)
    )

    pd.DataFrame({
        "future_hour": np.arange(1, 13),
        "forecasted_demand": forecast.flatten()
    }).to_csv(OUTPUT / "12_hour_surge_forecast.csv", index=False)

    print("\n12-HOUR ED SURGE FORECAST")
    print(forecast.flatten())

except Exception as error:
    print("\nTensorFlow not available or could not run:", error)


# FINAL REPORT

print("\n" + "=" * 55)
print("ED TRIAGE & BED-CAPACITY FORECASTER")
print("=" * 55)

print("Total patients:", len(patients))
print("Hospitals:", adt["hospital"].nunique())
print("Average length of stay:",
      round(patients["los_hours"].mean(), 2), "hours")
print("Average boarding delay:",
      round(patients["boarding_delay"].mean(), 2), "minutes")
print("High-acuity patients:",
      int(patients["high_acuity"].sum()))

print("\nGenerated files:")
print("1. Patient CSV dataset")
print("2. Pandas triage report")
print("3. GLM statistical model summary")
print("4. Scikit-learn classifier")
print("5. HDF5 multi-year admission records")
print("6. Bed occupancy simulation")
print("7. Shift heatmap and violin plot")
print("8. Multi-hospital ADT dataset")
print("9. SLA audit package source")
print("10. Optional PySpark and Keras outputs")

print("\nPROJECT EXECUTION COMPLETED")
