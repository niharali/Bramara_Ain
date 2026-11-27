"""Component classifiers, interlead agreement, fusion and fold-8 calibration."""
from functools import partial
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 918405
CANDIDATE = "agreement_pool"
ABLATIONS = ("constant_gate", "rhythm_without_fallback", "without_early_fusion", "probability_pool")
BASELINES = ("logistic", "svm", "forest", "extra_trees", "boosting", "mlp",
             "rhythm_forest", "hybrid_forest", "hybrid_boosting", "hybrid_average")
LAMBDAS = (.2, .5, .8)

def estimator(name, setting):
    if name == "logistic":
        classifier = LogisticRegression(C=setting, max_iter=1500)
    elif name == "svm":
        classifier = SVC(C=setting)
    elif name == "extra_trees":
        classifier = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=setting, random_state=SEED)
    elif name == "mlp":
        classifier = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=setting,
                                   max_iter=500, random_state=SEED)
    elif name.endswith("boosting"):
        classifier = HistGradientBoostingClassifier(max_leaf_nodes=setting, random_state=SEED)
    else:
        classifier = RandomForestClassifier(n_estimators=160, min_samples_leaf=setting, random_state=SEED)
    return make_pipeline(SimpleImputer(keep_empty_features=True, strategy="median", add_indicator=True),
                         StandardScaler(), classifier)

def feature_sets(morphology, rhythm):
    joint = np.column_stack((morphology, rhythm))
    return {name: rhythm if name == "rhythm_forest" else joint if name.startswith("hybrid_") else morphology
            for name in BASELINES[:-1]}

def agreement(rhythm):
    lead_rows = rhythm[:, :36].reshape(-1, 3, 12)
    out = np.zeros(len(rhythm))
    for i, leads in enumerate(lead_rows):
        valid = leads[np.isfinite(leads[:, :2]).all(axis=1), :2]
        if len(valid):
            peak_range, rr_range = np.ptp(valid, axis=0)
            out[i] = len(valid)/3 * np.exp(-peak_range/3 - rr_range/.15)
    return out

def clipped_logit(probability):
    return logit(np.clip(probability, 1e-6, 1-1e-6))

def component_scores(models, morphology, rhythm):
    features = feature_sets(morphology, rhythm)
    ranks = {}
    for name, model in models.items():
        if hasattr(model, "decision_function"):
            ranks[name] = model.decision_function(features[name])
        else:
            ranks[name] = clipped_logit(model.predict_proba(features[name])[:, 1])
    # Extract all component probabilities directly to implement the documented clip.
    probs = {name: np.clip(models[name].predict_proba(features[name])[:,1], 1e-6, 1-1e-6)
             for name in ("forest", "rhythm_forest", "hybrid_boosting")}
    ranks["hybrid_average"] = clipped_logit((probs["forest"]+probs["rhythm_forest"])/2)
    return ranks, probs, agreement(rhythm)

def pool(probs, quality, lam, probability=False):
    order = ("hybrid_boosting", "rhythm_forest", "forest")
    values = [probs[name] if probability else clipped_logit(probs[name]) for name in order]
    pooled = lam*values[0] + (1-lam)*(quality*values[1]+(1-quality)*values[2])
    return clipped_logit(pooled) if probability else pooled

def all_scores(models, morphology, rhythm, lam):
    ranks, probabilities, q = component_scores(models, morphology, rhythm)
    ranks[CANDIDATE] = pool(probabilities, q, lam)
    ranks["constant_gate"] = pool(probabilities, .5, lam)
    ranks["rhythm_without_fallback"] = pool(probabilities, 1., lam)
    ranks["without_early_fusion"] = pool(probabilities, q, 0.)
    ranks["probability_pool"] = pool(probabilities, q, lam, probability=True)
    return ranks, q

def calibrate(scores, labels):
    def objective(params):
        slope, intercept = params
        z = slope*scores + intercept
        residual = expit(z) - labels
        return (np.logaddexp(0,z).sum() - labels@z + .5*slope**2,
                np.array([residual@scores+slope, residual.sum()]))
    result = minimize(objective, [1.,0.], jac=True, method="L-BFGS-B", bounds=((1e-6,None),(None,None)))
    if not result.success:
        raise RuntimeError(result.message)
    a,b = result.x
    p = expit(a*scores+b)
    fpr,tpr,thresholds = roc_curve(labels,p,drop_intermediate=False)
    ok = np.isfinite(thresholds)
    threshold = thresholds[ok][np.argmax((tpr-fpr)[ok])]
    return {"slope":float(a), "intercept":float(b), "threshold":float(threshold)}
