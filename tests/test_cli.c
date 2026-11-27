/* The g16 command line as a process: the tracer switch and the exit codes. The binary is argv[1]. */
#include "test.h"
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *bin;
static const char *const STEP = "# hf sto-3g\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n";

static void write_text(const char *path, const char *text) {
    FILE *fp = fopen(path, "w");
    ASSERT_TRUE(fp != NULL);
    if (fp) fputs(text, fp), fclose(fp);
}

static size_t read_text(const char *path, char *buf, size_t cap) {
    FILE *fp = fopen(path, "r");
    size_t len = fp ? fread(buf, 1, cap - 1, fp) : 0;
    if (fp) fclose(fp);
    buf[len] = '\0';
    return len;
}

static int count_of(const char *text, const char *word) {
    int cnt = 0;
    for (; (text = strstr(text, word)); text++) cnt++;
    return cnt;
}

/* exit status of g16 with the arguments */
static int run_g16(const char *args) {
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "GAUSS_SCRDIR=. '%s' %s", bin, args);
    const int status = system(cmd);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static char json[1 << 22], plain[1 << 20], traced[1 << 20];

static void trace_covers_link_steps(void) {
    char two[512];
    snprintf(two, sizeof(two), "%s--Link1--\n%s", STEP, STEP);
    write_text("a.gjf", two);
    ASSERT_EQ(run_g16("a.gjf plain.log"), 0);
    ASSERT_TRUE(access("t.json", F_OK) != 0);
    ASSERT_EQ(run_g16("--trace=t.json a.gjf a.log"), 0);
    ASSERT_TRUE(read_text("t.json", json, sizeof(json)) > 0);
    ASSERT_TRUE(strstr(json, "\"traceEvents\"") != NULL);
    ASSERT_EQ(count_of(json, "\"gdft_job_run\""), 2);
    read_text("plain.log", plain, sizeof(plain));
    read_text("a.log", traced, sizeof(traced));
    ASSERT_TRUE(strstr(traced, "t.json") == NULL);
    ASSERT_EQ(count_of(plain, "\n"), count_of(traced, "\n"));
    /* the two word form, with the streams */
    ASSERT_EQ(run_g16("--trace u.json < a.gjf > s.log"), 0);
    ASSERT_TRUE(read_text("u.json", json, sizeof(json)) > 0);
    ASSERT_EQ(count_of(json, "\"gdft_job_run\""), 2);
}

static void trace_survives_error_termination(void) {
    write_text("b.gjf", "# hf sto-3g scf=(maxcycle=1) force\n\nwater\n\n0 1\nO 0 0 .12\nH 0 .76 -.47\nH 0 -.76 -.47\n\n");
    ASSERT_EQ(run_g16("--trace=v.json b.gjf b.log"), 1);
    ASSERT_TRUE(read_text("v.json", json, sizeof(json)) > 0);
    ASSERT_TRUE(strstr(json, "\"gdft_job_run\"") != NULL);
}

static void trace_write_failure_fails(void) {
    ASSERT_EQ(run_g16("--trace=/nonexistent/t.json a.gjf a.log 2> e.txt"), 1);
    ASSERT_TRUE(read_text("e.txt", plain, sizeof(plain)) > 0);
    ASSERT_TRUE(strstr(plain, "trace") != NULL);
    read_text("a.log", traced, sizeof(traced));
    ASSERT_TRUE(strstr(traced, "Normal termination") != NULL);
    /* a trace over the input, a missing value and unknown options are usage errors */
    ASSERT_EQ(run_g16("--trace=a.gjf a.gjf a.log 2> e.txt"), 2);
    ASSERT_EQ(run_g16("--trace 2> e.txt"), 2);
    ASSERT_EQ(run_g16("--trace= a.gjf 2> e.txt"), 2);
    ASSERT_EQ(run_g16("--help 2> e.txt"), 2);
}

int main(int argc, char **argv) {
    char dir[] = "/tmp/gdft_cli_XXXXXX";
    if (argc < 2 || !mkdtemp(dir) || chdir(dir)) return EXIT_FAILURE;
    bin = argv[1];
    trace_covers_link_steps();
    trace_survives_error_termination();
    trace_write_failure_fails();
    static const char *const FILES[] = {"a.gjf", "a.log", "plain.log", "s.log", "t.json", "u.json",
                                        "b.gjf", "b.log", "v.json",    "e.txt"};
    for (size_t i = 0; i < sizeof(FILES) / sizeof(FILES[0]); i++) remove(FILES[i]);
    /* a failed run keeps its scratch checkpoint */
    if (system("rm -f Gau-*.chk") || chdir("/")) return EXIT_FAILURE;
    rmdir(dir);
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
