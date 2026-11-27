#include "gdft.h"
#include "test.h"

int main(void) {
    /* Three-body dispersion gradient symmetry on equilateral triangle */
    const float x[9] = {0, 0, 0, 3, 0, 0, 1.5f, 2.598076f, 0};
    const float dist[9] = {0, 3, 3, 3, 0, 3, 3, 3, 0};
    const float c6[9] = {10, 10, 10, 10, 10, 10, 10, 10, 10};
    const float slp[9] = {0};
    const float rad[3] = {2.0f, 2.0f, 2.0f};
    float e = 0, grad[9] = {0}, dcn[3] = {0};
    ASSERT_EQ(gdft_3body(3, x, dist, c6, slp, rad, 1.0f, 1.0f, 16.0f, 1, &e, grad, dcn), 0);
    ASSERT_TRUE(isfinite(e));
    /* Net force must vanish by translational invariance */
    for (int a = 0; a < 3; a++)
        ASSERT_NEAR(grad[a] + grad[3 + a] + grad[6 + a], 0.0f, 1e-5);
    return _gdft_test_failures ? 1 : 0;
}
