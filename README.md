# ASTRA-AI
### AI-Assisted Exoplanet Candidate Detection and Assessment System

**Developed by:** Aryan Admane and Anannya Mirkute

---

## 1. Project Overview

ASTRA-AI is an artificial intelligence-assisted system developed to identify and assess potential exoplanets using astronomical data from NASA's **Kepler and Transiting Exoplanet Survey Satellite (TESS)** missions.

An exoplanet is a planet that orbits a star outside our Solar System. Thousands of exoplanet candidates are identified through space telescope observations, but analysing and checking these candidates requires considerable time and scientific effort.

ASTRA-AI aims to make this process more organised and efficient by combining machine learning, light-curve analysis, and scientific validation techniques.

The system analyses information about stars and planetary candidates, produces machine-learning classification scores, examines brightness changes in stars, and presents available validation evidence.

**The main goal is to assist exoplanet research by helping identify and prioritise promising candidates for further scientific investigation.**

## 2. Problem Statement

Space telescopes collect enormous amounts of astronomical data. Some stars show small decreases in brightness when a planet passes in front of them. This event is known as a transit.

However, similar brightness changes can also be caused by eclipsing binary stars, background objects, instrumental effects, and other sources.

Therefore, not every detected transit represents a genuine planet.

Manually examining large numbers of observations is time-consuming. ASTRA-AI addresses this challenge by developing an automated system that can:

- Analyse astronomical catalogue information.
- Classify potential planetary signals using machine learning.
- Examine stellar brightness measurements.
- Compare observed transit signals with expected planetary behaviour.
- Present supporting evidence and limitations in one interface.

## 3. Project Objectives

The main objectives of ASTRA-AI are:

1. To use Kepler and TESS astronomical catalogues for exoplanet candidate analysis.
2. To develop machine-learning models for distinguishing planet-like objects from false positives.
3. To process and visualise stellar light curves.
4. To examine transit signals using orbital information.
5. To evaluate detection performance using standard machine-learning metrics.
6. To investigate transit detection sensitivity through injection-recovery experiments.
7. To develop a user-friendly application for presenting candidate assessments.
8. To support researchers in prioritising candidates for additional investigation.

## 4. Data Sources

ASTRA-AI uses astronomical information from two NASA space missions.

### 4.1 Kepler Mission

The Kepler mission observed stars to identify planets using the transit method.

The Kepler Objects of Interest (KOI) catalogue provides information such as:

- Orbital period
- Transit duration
- Transit depth
- Planet radius
- Stellar temperature
- Stellar surface gravity
- Stellar radius
- Signal-to-noise information

The Kepler dataset is used to train and evaluate a Random Forest classification model.

### 4.2 TESS Mission

The Transiting Exoplanet Survey Satellite (TESS) observes large areas of the sky to identify planets orbiting nearby stars.

ASTRA-AI uses the TESS Objects of Interest (TOI) catalogue, which provides planetary and stellar parameters.

The system also uses available TESS light-curve observations for examining transit behaviour.

**Data sources:**

- NASA Exoplanet Archive: https://exoplanetarchive.ipac.caltech.edu/
- Mikulski Archive for Space Telescopes (MAST): https://mast.stsci.edu/
- NASA TESS Mission: https://science.nasa.gov/mission/tess/
- NASA Kepler Mission: https://science.nasa.gov/mission/kepler/

## 5. Methodology

ASTRA-AI follows a series of steps to assess potential exoplanet candidates.

### Step 1: Data Collection

Astronomical catalogues and light-curve observations are collected from NASA data archives.

The project uses catalogue information from Kepler and TESS, along with available light-curve files.

### Step 2: Data Preprocessing

The collected data is cleaned and prepared before model training.

The preprocessing stage includes:

- Identifying missing values.
- Selecting relevant astronomical features.
- Removing unsuitable records.
- Converting catalogue dispositions into model labels.
- Preparing training and testing datasets.

For the Kepler model, confirmed planets are assigned the positive class and false positives the negative class.

For the TESS model, confirmed planets and known planets are assigned the positive class, while false positives are assigned the negative class. Planet candidates are excluded from binary model training.

### Step 3: Machine Learning Classification

Random Forest classification is used to analyse the catalogue parameters.

A Random Forest combines multiple decision trees to produce a classification result.

ASTRA-AI uses separate models for Kepler and TESS because their catalogues contain different parameters and classification categories.

The models produce a positive-class score that indicates how strongly an input resembles the model's positive training class.

This score is not a calibrated probability that an object is a planet.

### Step 4: Light-Curve Analysis

A light curve shows how the brightness of a star changes over time.

When a planet passes in front of its host star, the observed brightness can decrease slightly.

ASTRA-AI supports:

- Loading light-curve data.
- Running-median detrending.
- Visualising the original and processed observations.
- Folding observations using a supplied orbital period and transit epoch.
- Examining the resulting transit pattern.

The phase-folded light curve helps compare observations from different orbital cycles.

It is a visual analysis using the supplied ephemeris and does not independently prove the orbital period.

### Step 5: Transit Search and Validation

The project includes additional scientific analysis modules and previously generated validation results.

These include:

- Box Least Squares (BLS) transit searches.
- Transit midpoint measurements.
- Transit depth measurements.
- Odd-even transit comparison.
- Secondary eclipse examination.
- Difference-image analysis.
- Injection-recovery experiments.

These methods help investigate whether a signal is consistent with a planetary transit and whether alternative explanations may exist.

### Step 6: Application Development

A Streamlit application provides an interface for selecting a mission, entering a target identifier, and viewing the available assessment results.

The application displays catalogue information, machine-learning scores, light-curve visualisations, and available validation evidence.

## 6. Machine Learning Models and Results

ASTRA-AI uses Random Forest models trained separately on Kepler and TESS catalogue data.

The following are the recorded held-out test results.

### 6.1 Kepler Random Forest Model

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 91.65% |
| Precision | 86.61% |
| Recall | 91.25% |
| F1-score | 88.87% |
| ROC-AUC | 0.9684 |

### 6.2 TESS Random Forest Model

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 84.95% |
| Precision | 84.41% |
| Recall | 86.76% |
| F1-score | 85.57% |
| ROC-AUC | 0.9156 |

These metrics describe performance on the respective held-out catalogue test datasets. They do not represent the accuracy of discovering new planets in the general astronomical population.

## 7. Case Study: TOI 4649.01

One of the important targets examined during the development of ASTRA-AI was **TOI 4649.01**, associated with TIC 404713783.

The target is listed as a planet candidate (PC) in the TESS catalogue.

The TESS catalogue provides the following orbital information:

| Parameter | Value |
|---|---:|
| Orbital period | 15.0758735 days |
| Transit duration | 3.502 hours |
| Transit depth | 645 ppm |
| Transit epoch | 2460233.687026 BJD |

The TESS Random Forest model produced a positive-class score of approximately **0.9984** for this candidate.

This score indicates similarity to the model's CP/KP positive training class. It is not a 99.84% probability that the object is a planet.

Further light-curve analysis was performed using observations from TESS Sectors 42, 43, 70, and 71.

The combined transit analysis measured a depth of approximately 636 ± 47 ppm, which is consistent with the catalogue depth.

Additional checks included odd-even transit comparison, secondary eclipse examination, transit midpoint measurements, and difference-image analysis.

These results provide supporting evidence for a transit-like signal. However, they do not independently establish the planetary nature of the candidate.

## 8. Injection-Recovery Experiment

An injection-recovery experiment was performed to examine the sensitivity of the transit-search pipeline.

Artificial transit signals of known depths were inserted into light-curve data. The BLS search was then used to determine whether those signals could be recovered.

The preliminary experiment used five injections at each depth.

| Injected Depth | Recovered | Recovery Rate |
|---|---:|---:|
| 200 ppm | 0/5 | 0% |
| 400 ppm | 0/5 | 0% |
| 600 ppm | 4/5 | 80% |
| 800 ppm | 5/5 | 100% |
| 1000 ppm | 5/5 | 100% |

These results provide an initial indication of detection sensitivity under the tested conditions.

The experiment is preliminary because only five injections were performed at each depth. A larger experiment is required for reliable completeness estimates.

## 9. Technologies Used

The project uses the following technologies and tools:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical calculations |
| Scikit-learn | Random Forest machine learning |
| Lightkurve / Astropy | Astronomical data analysis |
| SciPy | Scientific calculations |
| Matplotlib | Data visualisation |
| Streamlit | Interactive application |
| TensorFlow / Keras | CNN pilot development |
| Git and GitHub | Version control and project hosting |

## 10. Project Structure

The repository is organised into modules according to their functions.

```text
ASTRA-AI/
│
├── 02_Dataset/
├── 03_Data_preprocessing/
├── 05_Lightcurve_Analysis/
├── 06_Spectral_analysis/
├── 06_Lightcurve_AI/
├── 07_AI_Model/
│   └── saved_models/
├── 08_Application/
├── 09_Results/
├── src/
├── tests/
│
├── docs/
├── README.md
├── requirements.txt
└── LICENSE
```

The folders contain the datasets, preprocessing scripts, analysis modules, trained models, application code, results, and project documentation.

Some large raw datasets and intermediate files may need to be downloaded separately rather than stored in this repository.

## 11. Installation and Execution

### Requirements

- Python 3.10 or a compatible version supported by the project's dependencies.
- Git.
- Required Python packages listed in `requirements.txt`.

### Clone the Repository

```bash
git clone https://github.com/aryanadmane/Astra-AI.git
```

Move into the project directory:

```bash
cd Astra-AI
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run 08_Application/astra_ai.py
```

The application should open in a browser at the local Streamlit address.

**Note:** The required catalogue files and trained model files must be available in their expected project directories before running the relevant application features.

## 12. Current Limitations

ASTRA-AI is a research and development prototype. It has several limitations that should be considered.

- Catalogue-based machine-learning predictions are not independent confirmation of planets.
- The Random Forest scores are not calibrated planetary probabilities.
- The Kepler CNN pilot contains only eight targets and achieved 50% test accuracy. It is not considered a validated classifier.
- The injection-recovery experiment has a limited number of trials.
- The TOI 4649.01 analysis provides supporting transit evidence but does not establish a new planetary discovery.
- General-purpose TESS target pixel file processing and difference-image reprocessing are not integrated into the current application interface.
- Some datasets and intermediate files may require separate downloading.

## 13. Future Improvements

The project can be improved through further development in the following areas:

1. Expand the CNN training dataset using more Kepler and TESS light curves.
2. Develop and validate deep-learning models for transit detection.
3. Improve transit detection and period recovery.
4. Increase the number of injection-recovery experiments.
5. Integrate automated TESS target pixel file processing.
6. Improve background-source and false-positive identification.
7. Add more detailed statistical validation methods.
8. Extend the system to support additional astronomical surveys.
9. Improve the application interface and automated reporting.
10. Evaluate the system using larger and independent datasets.

## 14. Expected Contribution

ASTRA-AI aims to provide a structured workflow for analysing and prioritising exoplanet candidates.

By combining catalogue-based machine learning with light-curve analysis and scientific validation evidence, the system can help reduce the effort required to examine large candidate lists.

It is intended to support students, astronomy enthusiasts, and researchers who work with publicly available astronomical observations.

The system does not replace professional astronomical validation or follow-up observations. Instead, it provides an additional computational tool to assist the research process.

## 15. Project Contributors

**Aryan Admane**

**Anannya Mirkute**

Both contributors worked on the development of ASTRA-AI, including its data analysis, machine-learning components, scientific investigation, and application development.

## 16. Acknowledgements

We acknowledge NASA and the teams behind the Kepler and TESS missions for making astronomical observations publicly available.

We also acknowledge the NASA Exoplanet Archive and Mikulski Archive for Space Telescopes for providing access to valuable astronomical datasets.

---

## 17. Final Note

ASTRA-AI represents an effort to combine artificial intelligence and astronomical data analysis to assist in the search for planets beyond our Solar System.

**Our objective is not simply to classify data, but to make exoplanet candidate analysis more accessible, organised, and scientifically informative.**

*Built with Python, Machine Learning, and Astronomy.*
