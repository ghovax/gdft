#include "gdft.h"
#include "test.h"
#include "test_blas.h"

int main(void) {
    Blas bl = test_blas();
    /* Tensor invariants of diagonal 3x3 tensor diag(1, 2, 3) */
    float tensor[9] = {1, 0, 0, 0, 2, 0, 0, 0, 3};
    float iso = 0, aniso = 0;
    ASSERT_EQ(gdft_tensor_inv(&bl, tensor, &iso, &aniso, 1), 0);
    ASSERT_NEAR(iso, 2.0f, 1e-5);

    /* Vibrational thermodynamic terms */
    const float wn[3] = {1600.0f, 3600.0f, 3700.0f};
    double e_vib = 0, s_vib = 0;
    gdft_vib_terms(3, wn, 298.15, 100.0, 4.5563352529120e-6, 6.579683920502e15, &e_vib, &s_vib);
    ASSERT_TRUE(e_vib > 0.0 && s_vib >= 0.0);

    /* Krylov orthonormalization */
    float cand[6] = {1, 0, 0, 1, 1, 0};
    float out[6] = {0};
    int64_t kept = 0;
    ASSERT_EQ(gdft_krylov_orth(&bl, 2, 0, 3, 1e-6f, 1e-6f, cand, NULL, out, &kept), 0);
    ASSERT_EQ(kept, 2);
    return _gdft_test_failures ? 1 : 0;
}
