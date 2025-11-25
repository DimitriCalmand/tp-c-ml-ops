import joblib
import numpy as np

def generate_c_code(model):
    coefs = model.coef_
    intercept = model.intercept_
    n_features = len(coefs)

    c_code = "#include <stdio.h>\n\n"
    
    c_code += "float prediction(float *features, int n_features) {\n"
    c_code += f"    float prediction = {intercept};\n"
    c_code += f"    float coefs[] = {{ {', '.join(map(str, coefs))} }};\n\n"
    c_code += "    for (int i = 0; i < n_features; i++) {\n"
    c_code += "        prediction += coefs[i] * features[i];\n"
    c_code += "    }\n"
    c_code += "    return prediction;\n"
    c_code += "}\n\n"

    c_code += "int main() {\n"
    c_code += f"    float features[] = {{ {', '.join(['1.0'] * n_features)} }};\n"
    c_code += f"    int n_features = {n_features};\n"
    c_code += "    printf(\"%f\\n\", prediction(features, n_features));\n"
    c_code += "    return 0;\n"
    c_code += "}\n"
    
    return c_code

if __name__ == "__main__":
    try:
        model = joblib.load('regression.joblib')
        
        c_content = generate_c_code(model)
        
        with open('model.c', 'w') as f:
            f.write(c_content)
            
        print("Code C généré dans model.c")
        print("Commande de compilation : gcc model.c -o model")
        
    except FileNotFoundError:
        print("Erreur : 'regression.joblib' introuvable.")