# !pip install gradio numpy pandas scikit-learn matplotlib seaborn plotly scipy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy import stats
import time
import warnings
warnings.filterwarnings('ignore')

def generate_realistic_cfdna_data(n_samples=1000):
    np.random.seed(42)
    data = {
        'mean_fragment_length': np.concatenate([
            np.random.normal(167, 8, n_samples//2),
            np.random.normal(155, 12, n_samples//2)
        ]),
        'short_fragment_ratio': np.concatenate([
            np.random.normal(0.18, 0.04, n_samples//2),
            np.random.normal(0.28, 0.06, n_samples//2)
        ]),
        'fragment_size_ratio': np.concatenate([
            np.random.normal(0.85, 0.05, n_samples//2),
            np.random.normal(0.72, 0.08, n_samples//2)
        ]),
        'global_methylation': np.concatenate([
            np.random.normal(0.72, 0.08, n_samples//2),
            np.random.normal(0.63, 0.10, n_samples//2)
        ]),
        'promoter_methylation': np.concatenate([
            np.random.normal(0.15, 0.05, n_samples//2),
            np.random.normal(0.35, 0.08, n_samples//2)
        ]),
        'hypermethylated_sites': np.concatenate([
            np.random.poisson(2.5, n_samples//2),
            np.random.poisson(8.2, n_samples//2)
        ]),
        'mutation_burden': np.concatenate([
            np.random.poisson(0.8, n_samples//2),
            np.random.poisson(4.2, n_samples//2)
        ]),
        'driver_mutations': np.concatenate([
            np.random.poisson(0.1, n_samples//2),
            np.random.poisson(1.8, n_samples//2)
        ]),
        'EGFR_mutation_score': np.concatenate([
            np.random.beta(1, 20, n_samples//2),
            np.random.beta(5, 5, n_samples//2)
        ]),
        'cnv_burden': np.concatenate([
            np.random.normal(0.05, 0.02, n_samples//2),
            np.random.normal(0.22, 0.08, n_samples//2)
        ]),
        'arm_level_events': np.concatenate([
            np.random.poisson(0.3, n_samples//2),
            np.random.poisson(2.1, n_samples//2)
        ]),
        'end_motif_ratio': np.concatenate([
            np.random.normal(0.12, 0.03, n_samples//2),
            np.random.normal(0.21, 0.05, n_samples//2)
        ]),
        'age': np.random.normal(62, 10, n_samples),
        'smoking_pack_years': np.concatenate([
            np.random.normal(12, 8, n_samples//2),
            np.random.normal(35, 15, n_samples//2)
        ]),
    }
    df = pd.DataFrame(data)
    df['has_cancer'] = np.concatenate([np.zeros(n_samples//2), np.ones(n_samples//2)])
    for col in df.columns:
        if col != 'has_cancer':
            df[col] += np.random.normal(0, df[col].std() * 0.05, n_samples)
    return df

import os

model_file = 'lung_cancer_cfdna_model.pkl'
scaler_file = 'lung_cancer_scaler.pkl'

# Look for model files in current folder or api/ folder
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, model_file)
scaler_path = os.path.join(current_dir, scaler_file)

if os.path.exists(model_path) and os.path.exists(scaler_path):
    print("Loading pre-trained model and scaler...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
else:
    print("Generating realistic synthetic cfDNA dataset...")
    cfdna_df = generate_realistic_cfdna_data(1000)
    X = cfdna_df.drop('has_cancer', axis=1)
    y = cfdna_df['has_cancer']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("\n=== MODEL TRAINING ===")
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    try:
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        print("Model and scaler saved")
    except Exception as e:
        print(f"Could not save model/scaler (read-only filesystem?): {e}")

def create_fragmentomics_plot(mean_fragment, short_fragment):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=['Healthy Range', 'Patient Value'],
        y=[167, mean_fragment],
        name='Mean Fragment Length',
        marker_color=['#4CAF50', '#2196F3'],
        hovertemplate='<b>%{x}</b><br>Value: %{y} bp<extra></extra>'
    ))
    fig.add_trace(go.Bar(
        x=['Healthy Range', 'Patient Value'],
        y=[0.18, short_fragment],
        name='Short Fragment Ratio',
        marker_color=['#4CAF50', '#FF5252'],
        hovertemplate='<b>%{x}</b><br>Value: %{y}<extra></extra>',
        visible=False
    ))
    fig.update_layout(
        title='Fragmentomics Analysis',
        yaxis_title='Value',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333'),
        updatemenus=[{
            'buttons': [
                {
                    'args': [{'visible': [True, False]}, {'title': 'Fragmentomics Analysis - Mean Fragment Length'}],
                    'label': 'Mean Fragment Length',
                    'method': 'update'
                },
                {
                    'args': [{'visible': [False, True]}, {'title': 'Fragmentomics Analysis - Short Fragment Ratio'}],
                    'label': 'Short Fragment Ratio',
                    'method': 'update'
                }
            ],
            'direction': 'down',
            'showactive': True,
            'x': 0.1,
            'y': 1.15
        }]
    )
    return fig

def create_methylation_plot(global_methyl, promoter_methyl, hypermethylated_sites):
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[global_methyl, promoter_methyl, hypermethylated_sites/10, 0.7, 0.15, 0.25],
        theta=['Global Methylation', 'Promoter Methylation', 'Hypermethylated Sites', 'Healthy Global', 'Healthy Promoter', 'Healthy Sites'],
        fill='toself',
        name='Patient Values',
        hovertemplate='<b>%{theta}</b><br>Value: %{r}<extra></extra>',
        line_color='#2196F3'
    ))
    fig.add_trace(go.Scatterpolar(
        r=[0.72, 0.15, 0.25, 0.72, 0.15, 0.25],
        theta=['Global Methylation', 'Promoter Methylation', 'Hypermethylated Sites', 'Healthy Global', 'Healthy Promoter', 'Healthy Sites'],
        fill='toself',
        name='Healthy Range',
        hovertemplate='<b>%{theta}</b><br>Value: %{r}<extra></extra>',
        line_color='#4CAF50',
        opacity=0.5
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title='Methylation Profile Analysis',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333')
    )
    return fig

def create_mutation_plot(mutation_burden, driver_mutations):
    fig = go.Figure()
    sizes = [driver_mutations * 20, 0.1 * 20, 1.8 * 20]
    fig.add_trace(go.Scatter(
        x=[mutation_burden, 0.8, 4.2],
        y=[driver_mutations, 0.1, 1.8],
        mode='markers',
        marker=dict(
            size=sizes,
            color=['#2196F3', '#4CAF50', '#FF5252'],
            opacity=[1, 0.6, 0.6]
        ),
        text=['Patient', 'Healthy Avg', 'Cancer Avg'],
        hovertemplate='<b>%{text}</b><br>Mutation Burden: %{x}<br>Driver Mutations: %{y}<extra></extra>',
        name=''
    ))
    fig.update_layout(
        title='Mutation Analysis',
        xaxis_title='Mutation Burden (mutations/Mb)',
        yaxis_title='Driver Mutations Count',
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#333')
    )
    return fig

def create_cnv_plot(cnv_burden):
    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode = "gauge+number",
        value = cnv_burden * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "CNV Burden (%)", 'font': {'color': '#333', 'size': 16}},
        gauge = {
            'axis': {'range': [0, 50], 'tickcolor': '#333', 'tickfont': {'color': '#333'}},
            'bar': {'color': "#2196F3"},
            'steps': [
                {'range': [0, 10], 'color': "#4CAF50"},
                {'range': [10, 25], 'color': "#FFC107"},
                {'range': [25, 50], 'color': "#FF5252"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 22
            }
        }
    ))
    fig.update_layout(
        title='Copy Number Variation Analysis',
        height=300,
        font=dict(color='#333'),
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def create_bio_xplore_ui():
    with gr.Blocks(title="BIO-XPLORE - Lung Cancer Detection",
                  theme=gr.themes.Soft(primary_hue="green", secondary_hue="gray"),
                  css="""
                  .gradio-container {
                      background: url('https://images.unsplash.com/photo-1532938911079-1b06ac7ceec7?ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&w=2070&q=80') no-repeat center center fixed;
                      background-size: cover;
                      position: relative;
                  }
                  .gradio-container::before {
                      content: '';
                      position: absolute;
                      top: 0;
                      left: 0;
                      right: 0;
                      bottom: 0;
                      background: rgba(46, 125, 50, 0.85);
                      z-index: 0;
                  }
                  .gradio-container > * {
                      position: relative;
                      z-index: 1;
                  }
                  .cursor-mask {
                      position: fixed;
                      top: 0;
                      left: 0;
                      width: 100%;
                      height: 100%;
                      pointer-events: none;
                      z-index: 2;
                      background: radial-gradient(circle at var(--x, 50%) var(--y, 50%), transparent 100px, rgba(46, 125, 50, 0.9) 200px);
                  }
                  .title-container {
                      text-align: center;
                      padding: 80px 20px;
                      color: white;
                      margin-bottom: 20px;
                  }
                  .title-container h1 {
                      font-size: 4em;
                      margin: 0;
                      font-weight: 800;
                      text-shadow: 3px 3px 6px rgba(0,0,0,0.3);
                      letter-spacing: 2px;
                  }
                  .title-container p {
                      font-size: 1.5em;
                      margin: 20px 0 40px 0;
                      opacity: 0.9;
                      font-weight: 300;
                  }
                  .welcome-btn {
                      background: white !important;
                      color: #2E7D32 !important;
                      border: none !important;
                      padding: 16px 40px !important;
                      border-radius: 50px !important;
                      font-size: 1.2em !important;
                      font-weight: 600 !important;
                      box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
                      transition: all 0.3s ease !important;
                  }
                  .welcome-btn:hover {
                      transform: translateY(-3px) !important;
                      box-shadow: 0 6px 20px rgba(0,0,0,0.25) !important;
                  }
                  .sidebar {
                      background: linear-gradient(180deg, #2E7D32, #4CAF50);
                      padding: 20px;
                      border-radius: 10px;
                      color: white;
                      height: 100%;
                  }
                  .sidebar .item {
                      padding: 12px 15px;
                      margin: 8px 0;
                      border-radius: 5px;
                      cursor: pointer;
                      transition: all 0.3s ease;
                  }
                  .sidebar .item:hover {
                      background-color: rgba(255,255,255,0.2);
                  }
                  .sidebar .item.active {
                      background-color: rgba(255,255,255,0.3);
                      font-weight: bold;
                  }
                  .content-panel {
                      background-color: white;
                      padding: 25px;
                      border-radius: 10px;
                      box-shadow: 0 4px 8px rgba(0,0,0,0.05);
                      height: 100%;
                  }
                  .risk-high {
                      background-color: #FFEBEE;
                      border-left: 5px solid #F44336;
                      padding: 20px;
                      border-radius: 5px;
                      margin-bottom: 20px;
                  }
                  .risk-low {
                      background-color: #E8F5E9;
                      border-left: 5px solid #4CAF50;
                      padding: 20px;
                      border-radius: 5px;
                      margin-bottom: 20px;
                  }
                  .btn-primary {
                      background: linear-gradient(135deg, #2E7D32, #4CAF50) !important;
                      color: white !important;
                      border: none !important;
                      padding: 12px 25px !important;
                      border-radius: 5px !important;
                  }
                  .btn-secondary {
                      background-color: #f5f5f5 !important;
                      color: #333 !important;
                      border: 1px solid #ddd !important;
                      padding: 12px 25px !important;
                      border-radius: 5px !important;
                  }
                  .form-section {
                      background-color: #f9f9f9;
                      padding: 20px;
                      border-radius: 10px;
                      margin-bottom: 20px;
                  }
                  .form-section h3 {
                      margin-top: 0;
                      color: #2E7D32;
                  }
                  .report-container {
                      background-color: #f9f9f9;
                      padding: 25px;
                      border-radius: 10px;
                      margin-top: 20px;
                  }
                  .tab-button {
                      padding: 10px 20px;
                      margin: 5px;
                      border-radius: 5px;
                      background-color: #f5f5f5;
                      border: 1px solid #ddd;
                      cursor: pointer;
                  }
                  .tab-button.active {
                      background-color: #4CAF50;
                      color: white;
                      border: none;
                  }
                  @keyframes fadeIn {
                      from { opacity: 0; }
                      to { opacity: 1; }
                  }
                  .fade-in {
                      animation: fadeIn 0.5s;
                  }
                  @media (max-width: 768px) {
                      .title-container h1 {
                          font-size: 2.5em;
                      }
                      .title-container p {
                          font-size: 1.2em;
                      }
                      .welcome-btn {
                          padding: 14px 30px !important;
                          font-size: 1.1em !important;
                      }
                  }
                  """) as demo:
        patient_data = gr.State({})
        current_page = gr.State("welcome")
        active_tab = gr.State("results")
        with gr.Column(visible=True, elem_classes=["fade-in"], elem_id="welcome_page") as welcome_page:
            gr.Markdown(
                """
                <div class="title-container">
                    <h1>BIO-XPLORE</h1>
                    <p>Advanced Lung Cancer Detection via Liquid Biopsy</p>
                </div>
                """,
                elem_id="welcome_title"
            )
            next_to_demographics = gr.Button("Get Started", elem_classes=["welcome-btn"])
        with gr.Column(visible=False, elem_classes=["fade-in"]) as demographics_page:
            gr.Markdown(
                """
                <div style="text-align: center;">
                    <h2>Patient Demographic Information</h2>
                    <p>Please provide basic information about the patient</p>
                </div>
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Column(elem_classes=["form-section"]):
                        gr.Markdown("### Personal Details")
                        patient_id = gr.Textbox(label="Patient ID", value="PT-2023-001", interactive=True)
                        age = gr.Slider(minimum=18, maximum=100, value=45, label="Age", interactive=True)
                        gender = gr.Radio(choices=["Male", 'Female', "Other"], label="Gender", value="Male", interactive=True)
                with gr.Column(scale=1):
                    with gr.Column(elem_classes=["form-section"]):
                        gr.Markdown("### Lifestyle Factors")
                        smoking_history = gr.Slider(minimum=0, maximum=100, value=5,
                                                   label="Smoking History (Pack-Years)", interactive=True)
                        gr.Markdown("### Clinical History")
                        prior_cancer = gr.Radio(choices=["No", "Yes"], label="Prior Cancer History", value="No", interactive=True)
            with gr.Row():
                back_to_welcome = gr.Button("Back", elem_classes=["btn-secondary"])
                next_to_clinical = gr.Button("Continue to Clinical Data", elem_classes=["btn-primary"])
        with gr.Column(visible=False, elem_classes=["fade-in"]) as clinical_page:
            gr.Markdown(
                """
                <div style="text-align: center;">
                    <h2>Clinical and cfDNA Analysis Data</h2>
                    <p>Please provide laboratory results from the liquid biopsy</p>
                </div>
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Column(elem_classes=["form-section"]):
                        gr.Markdown("### Fragmentomics Analysis")
                        mean_fragment = gr.Slider(minimum=120, maximum=200, value=168,
                                                 label="Mean Fragment Length (bp)", interactive=True)
                        short_fragment = gr.Slider(minimum=0.1, maximum=0.5, value=0.18,
                                                  label="Short Fragment Ratio (<150bp)", interactive=True)
                    with gr.Column(elem_classes=["form-section"]):
                        gr.Markdown("### Methylation Profile")
                        global_methyl = gr.Slider(minimum=0.5, maximum=0.9, value=0.73,
                                                 label="Global Methylation Ratio", interactive=True)
                        promoter_methyl = gr.Slider(minimum=0.1, maximum=0.5, value=0.16,
                                                   label="Promoter Methylation Ratio", interactive=True)
                with gr.Column(scale=1):
                    with gr.Column(elem_classes=["form-section"]):
                        gr.Markdown("### Genetic Alterations")
                        mutation_burden = gr.Slider(minimum=0, maximum=10, value=1.2,
                                                   label="Mutation Burden (mutations/Mb)", interactive=True)
                        driver_mutations = gr.Slider(minimum=0, maximum=5, value=0.3,
                                                    label="Driver Mutations Count", interactive=True)
                    with gr.Column(elem_classes=["form-section"]):
                        gr.Markdown("### Genomic Instability")
                        cnv_burden = gr.Slider(minimum=0, maximum=0.5, value=0.07,
                                              label="Copy Number Variation Burden", interactive=True)
                        hypermethylated_sites = gr.Slider(minimum=0, maximum=15, value=3,
                                                        label="Hypermethylated Sites Count", interactive=True)
            with gr.Row():
                back_to_demographics = gr.Button("Back", elem_classes=["btn-secondary"])
                next_to_analysis = gr.Button("Analyze Sample", elem_classes=["btn-primary"])
        with gr.Column(visible=False, elem_classes=["fade-in"]) as analysis_page:
            gr.Markdown(
                """
                <div style="text-align: center;">
                    <h2>Analysis Results</h2>
                    <p>AI-Powered Lung Cancer Risk Assessment</p>
                </div>
                """
            )
            with gr.Row():
                with gr.Column(scale=1, min_width=200):
                    with gr.Column(elem_classes=["sidebar"]):
                        gr.Markdown("### Analysis Sections")
                        menu_results = gr.Button("Results Overview", elem_classes=["item"])
                        menu_fragmentomics = gr.Button("Fragmentomics", elem_classes=["item"])
                        menu_methylation = gr.Button("Methylation", elem_classes=["item"])
                        menu_mutations = gr.Button("Mutations", elem_classes=["item"])
                        menu_cnv = gr.Button("CNV Analysis", elem_classes=["item"])
                with gr.Column(scale=4):
                    with gr.Column(elem_classes=["content-panel"]):
                        with gr.Column(visible=True) as results_tab:
                            risk_output = gr.HTML(
                                value="<div style='padding: 20px; text-align: center;'>"
                                      "<h3>Submit data to analyze</h3></div>"
                            )
                            confidence_gauge = gr.Plot()
                            gr.Markdown("### Detailed Clinical Report")
                            with gr.Column(elem_classes=["report-container"]):
                                report_output = gr.Markdown("Complete the form and submit to generate a detailed clinical report.")
                        with gr.Column(visible=False) as fragmentomics_tab:
                            fragmentomics_plot = gr.Plot()
                            gr.Markdown("""
                            **Fragmentomics Analysis** examines the size distribution of cell-free DNA fragments.
                            Cancer-derived DNA tends to be more fragmented than DNA from healthy cells.
                            """)
                        with gr.Column(visible=False) as methylation_tab:
                            methylation_plot = gr.Plot()
                            gr.Markdown("""
                            **Methylation Analysis** evaluates epigenetic modifications to DNA.
                            Cancer often shows abnormal methylation patterns, particularly hypermethylation of tumor suppressor genes.
                            """)
                        with gr.Column(visible=False) as mutations_tab:
                            mutations_plot = gr.Plot()
                            gr.Markdown("""
                            **Mutation Analysis** identifies genetic alterations in the DNA.
                            Elevated mutation burden and specific driver mutations are hallmarks of cancer.
                            """)
                        with gr.Column(visible=False) as cnv_tab:
                            cnv_plot = gr.Plot()
                            gr.Markdown("""
                            **Copy Number Variation (CNV) Analysis** detects gains or losses of large DNA segments.
                            Genomic instability with CNVs is a characteristic feature of cancer cells.
                            """)
            with gr.Row():
                back_to_clinical = gr.Button("Back to Clinical Data", elem_classes=["btn-secondary"])
                new_analysis = gr.Button("New Analysis", elem_classes=["btn-primary"])
        def navigate_to_demographics():
            return [
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "demographics"
            ]
        def navigate_to_clinical(patient_id_val, age_val, gender_val, smoking_val, prior_cancer_val):
            patient_data = {
                "patient_id": patient_id_val,
                "age": age_val,
                "gender": gender_val,
                "smoking_history": smoking_val,
                "prior_cancer": prior_cancer_val
            }
            return [
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "clinical",
                patient_data
            ]
        def navigate_to_analysis(mean_frag, short_frag, global_meth, promoter_meth,
                                mutation_burd, driver_mut, cnv_burd, hyper_sites, patient_data):
            patient_data.update({
                "mean_fragment": mean_frag,
                "short_fragment": short_frag,
                "global_methylation": global_meth,
                "promoter_methylation": promoter_meth,
                "mutation_burden": mutation_burd,
                "driver_mutations": driver_mut,
                "cnv_burden": cnv_burd,
                "hypermethylated_sites": hyper_sites
            })
            input_features = np.array([[
                mean_frag, short_frag, 0.3 - short_frag,
                global_meth, promoter_meth, hyper_sites,
                mutation_burd, driver_mut, 0.1,
                cnv_burd, 0.3,
                0.12,
                patient_data["age"], patient_data["smoking_history"]
            ]])
            input_scaled = scaler.transform(input_features)
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1]
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = probability * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Cancer Probability", 'font': {'color': '#333', 'size': 16}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickcolor': '#333', 'tickfont': {'color': '#333'}},
                    'bar': {'color': "#2196F3"},
                    'steps': [
                        {'range': [0, 20], 'color': "#4CAF50"},
                        {'range': [20, 60], 'color': "#FFC107"},
                        {'range': [60, 100], 'color': "#FF5252"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig_gauge.update_layout(
                height=250,
                margin=dict(l=20, r=20, t=50, b=20),
                font=dict(color='#333'),
                paper_bgcolor='rgba(0,0,0,0)'
            )
            if prediction == 1:
                risk_html = f"""
                <div class="risk-high">
                    <h2 style='color: #C62828; margin-top: 0;'>HIGH RISK</h2>
                    <p style='font-size: 1.2em;'>Lung cancer biomarkers detected with {probability*100:.1f}% confidence</p>
                    <p><strong>Recommendation:</strong> Further diagnostic testing recommended (CT scan, biopsy)</p>
                </div>
                """
            else:
                risk_html = f"""
                <div class="risk-low">
                    <h2 style='color: #2E7D32; margin-top: 0;'>LOW RISK</h2>
                    <p style='font-size: 1.2em;'>No significant lung cancer biomarkers detected ({probability*100:.1f}% confidence)</p>
                    <p><strong>Recommendation:</strong> Routine screening as per standard guidelines</p>
                </div>
                """
            report = f"""
            ## Clinical Analysis Report
            **Patient:** {patient_data['patient_id']} | **Age:** {patient_data['age']} | **Gender:** {patient_data['gender']}
            ### Test Results Summary
            - **Cancer Probability:** {probability*100:.1f}%
            - **Risk Category:** {'High' if prediction == 1 else 'Low'}
            - **Confidence Level:** {'High' if probability > 0.7 or probability < 0.3 else 'Moderate'}
            ### Key Findings
            - **Fragmentomics:** {'Abnormal fragment size distribution' if mean_frag < 160 else 'Normal fragment pattern'}
            - **Methylation:** {'Hypermethylation detected' if promoter_meth > 0.25 else 'Normal methylation profile'}
            - **Mutations:** {'Elevated mutation burden' if mutation_burd > 2.5 else 'Normal mutation load'}
            - **CNV:** {'Copy number alterations present' if cnv_burd > 0.15 else 'No significant CNVs'}
            ### Clinical Interpretation
            Based on the cfDNA analysis, this sample shows {'several characteristics associated with lung cancer' if prediction == 1 else 'no strong evidence of lung cancer'}.
            ### Next Steps
            {'Further diagnostic evaluation is recommended, including imaging and possible tissue biopsy.' if prediction == 1 else 'Routine follow-up as per standard screening guidelines is recommended.'}
            *Report generated on: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}*
            """
            frag_plot = create_fragmentomics_plot(mean_frag, short_frag)
            meth_plot = create_methylation_plot(global_meth, promoter_meth, hyper_sites)
            mut_plot = create_mutation_plot(mutation_burd, driver_mut)
            cnv_plot_obj = create_cnv_plot(cnv_burd)
            return [
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                "analysis",
                patient_data,
                risk_html,
                fig_gauge,
                report,
                frag_plot,
                meth_plot,
                mut_plot,
                cnv_plot_obj,
                "results"
            ]
        def navigate_back_to_welcome():
            return [
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "welcome"
            ]
        def navigate_back_to_demographics():
            return [
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "demographics"
            ]
        def navigate_back_to_clinical():
            return [
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "clinical"
            ]
        def show_results_tab():
            return [
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "results"
            ]
        def show_fragmentomics_tab():
            return [
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "fragmentomics"
            ]
        def show_methylation_tab():
            return [
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "methylation"
            ]
        def show_mutations_tab():
            return [
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "mutations"
            ]
        def show_cnv_tab():
            return [
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                "cnv"
            ]
        next_to_demographics.click(
            fn=navigate_to_demographics,
            inputs=[],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page]
        )
        next_to_clinical.click(
            fn=navigate_to_clinical,
            inputs=[patient_id, age, gender, smoking_history, prior_cancer],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page, patient_data]
        )
        next_to_analysis.click(
            fn=navigate_to_analysis,
            inputs=[mean_fragment, short_fragment, global_methyl, promoter_methyl,
                   mutation_burden, driver_mutations, cnv_burden, hypermethylated_sites, patient_data],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page, patient_data,
                    risk_output, confidence_gauge, report_output, fragmentomics_plot, methylation_plot, mutations_plot, cnv_plot, active_tab]
        )
        back_to_welcome.click(
            fn=navigate_back_to_welcome,
            inputs=[],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page]
        )
        back_to_demographics.click(
            fn=navigate_back_to_demographics,
            inputs=[],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page]
        )
        back_to_clinical.click(
            fn=navigate_back_to_clinical,
            inputs=[],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page]
        )
        new_analysis.click(
            fn=navigate_back_to_welcome,
            inputs=[],
            outputs=[welcome_page, demographics_page, clinical_page, analysis_page, current_page]
        )
        menu_results.click(
            fn=show_results_tab,
            inputs=[],
            outputs=[results_tab, fragmentomics_tab, methylation_tab, mutations_tab, cnv_tab, active_tab]
        )
        menu_fragmentomics.click(
            fn=show_fragmentomics_tab,
            inputs=[],
            outputs=[results_tab, fragmentomics_tab, methylation_tab, mutations_tab, cnv_tab, active_tab]
        )
        menu_methylation.click(
            fn=show_methylation_tab,
            inputs=[],
            outputs=[results_tab, fragmentomics_tab, methylation_tab, mutations_tab, cnv_tab, active_tab]
        )
        menu_mutations.click(
            fn=show_mutations_tab,
            inputs=[],
            outputs=[results_tab, fragmentomics_tab, methylation_tab, mutations_tab, cnv_tab, active_tab]
        )
        menu_cnv.click(
            fn=show_cnv_tab,
            inputs=[],
            outputs=[results_tab, fragmentomics_tab, methylation_tab, mutations_tab, cnv_tab, active_tab]
        )
        demo.load(
            fn=None,
            inputs=None,
            outputs=None,
            js="""
            function() {
                const mask = document.createElement('div');
                mask.className = 'cursor-mask';
                document.body.appendChild(mask);
                document.addEventListener('mousemove', (e) => {
                    mask.style.setProperty('--x', e.clientX + 'px');
                    mask.style.setProperty('--y', e.clientY + 'px');
                });
                function updateMaskVisibility() {
                    const welcomePage = document.querySelector('[data-testid="welcome_page"]');
                    if (welcomePage && welcomePage.style.display !== 'none') {
                        mask.style.display = 'block';
                    } else {
                        mask.style.display = 'none';
                    }
                }
                updateMaskVisibility();
                const observer = new MutationObserver(updateMaskVisibility);
                observer.observe(document.body, { childList: true, subtree: true });
            }
            """
        )
    return demo

if __name__ == "__main__":
    print("\n=== LAUNCHING BIO-XPLORE UI ===")
    bio_xplore_ui = create_bio_xplore_ui()
    bio_xplore_ui.launch(share=True, debug=True)
