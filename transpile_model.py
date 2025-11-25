import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

def generate_linear_code(model):
    coefs = model.coef_
    intercept = model.intercept_
    if isinstance(intercept, (list, np.ndarray)):
        intercept = intercept[0]
    
    n_features = len(coefs.flatten())
    
    c_code = f"float prediction(float *features, int n_features) {{\n"
    c_code += f"    float result = {intercept};\n"
    c_code += f"    float coefs[] = {{ {', '.join(map(str, coefs.flatten()))} }};\n"
    c_code += f"    for (int i = 0; i < {n_features}; i++) {{\n"
    c_code += f"        result += coefs[i] * features[i];\n"
    c_code += f"    }}\n"
    c_code += f"    return result;\n"
    c_code += "}\n"
    return c_code, n_features

def generate_logistic_code(model):
    coefs = model.coef_
    intercept = model.intercept_
    if isinstance(intercept, (list, np.ndarray)):
        intercept = intercept[0]
        
    n_features = len(coefs.flatten())

    c_code = "float sigmoid(float x) {\n"
    c_code += "    return 1.0f / (1.0f + exp(-x));\n"
    c_code += "}\n\n"
    
    c_code += f"float prediction(float *features, int n_features) {{\n"
    c_code += f"    float z = {intercept};\n"
    c_code += f"    float coefs[] = {{ {', '.join(map(str, coefs.flatten()))} }};\n"
    c_code += f"    for (int i = 0; i < {n_features}; i++) {{\n"
    c_code += f"        z += coefs[i] * features[i];\n"
    c_code += f"    }}\n"
    c_code += f"    return sigmoid(z);\n"
    c_code += "}\n"
    return c_code, n_features

def tree_to_code(tree, node_id, indent):
    left_child = tree.children_left[node_id]
    right_child = tree.children_right[node_id]
    
    indent_str = "    " * indent

    if left_child == -1: 
        value = tree.value[node_id]
        class_id = np.argmax(value)
        return f"{indent_str}return {float(class_id)};\n"
    else:
        feature = tree.feature[node_id]
        threshold = tree.threshold[node_id]
        
        code = f"{indent_str}if (features[{feature}] <= {threshold}) {{\n"
        code += tree_to_code(tree, left_child, indent + 1)
        code += f"{indent_str}}} else {{\n"
        code += tree_to_code(tree, right_child, indent + 1)
        code += f"{indent_str}}}\n"
        return code

def generate_tree_code(model):
    tree = model.tree_
    n_features = model.n_features_in_
    
    c_code = f"float prediction(float *features, int n_features) {{\n"
    c_code += tree_to_code(tree, 0, 1)
    c_code += "}\n"
    return c_code, n_features

def generate_c_file(model_path):
    model = joblib.load(model_path)
    
    c_content = "#include <stdio.h>\n#include <math.h>\n\n"
    n_features = 0

    if isinstance(model, LinearRegression):
        code, n_features = generate_linear_code(model)
        c_content += code
    elif isinstance(model, LogisticRegression):
        code, n_features = generate_logistic_code(model)
        c_content += code
    elif isinstance(model, (DecisionTreeClassifier, DecisionTreeRegressor)):
        code, n_features = generate_tree_code(model)
        c_content += code
    else:
        print("Modèle non supporté")
        return

    c_content += "\nint main() {\n"
    c_content += f"    float features[{n_features}];\n"
    c_content += f"    for(int i=0; i<{n_features}; i++) features[i] = 1.0f;\n"
    c_content += f"    printf(\"%f\\n\", prediction(features, {n_features}));\n"
    c_content += "    return 0;\n"
    c_content += "}\n"

    with open('model.c', 'w') as f:
        f.write(c_content)
    
    print("Fichier model.c généré.")
    print("Compilation : gcc model.c -o model -lm")

if __name__ == "__main__":
    # Remplacer par le nom de votre fichier modèle
    generate_c_file('regression.joblib')