#include <stdio.h>
#include <math.h>

float prediction(float *features, int n_features) {
    float result = -8152.937710156519;
    float coefs[] = { 717.2583697096838, 36824.1959742563, 101571.84002157034 };
    for (int i = 0; i < 3; i++) {
        result += coefs[i] * features[i];
    }
    return result;
}

int main() {
    float features[3];
    for(int i=0; i<3; i++) features[i] = 1.0f;
    printf("%f\n", prediction(features, 3));
    return 0;
}
