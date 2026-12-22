/* Only run with the CPU driver double supplied by cuda_moe.sh. */
#include "../c/linfer_host_shim.c"
#include <assert.h>
extern void lean_initialize_runtime_module(void);
#ifdef NDEBUG
#error Assertions required
#endif

static void run(lean_object *path, const char *name, unsigned tag, unsigned m, unsigned h, unsigned ei) {
    unsigned bits[] = {2,3,4,8}, tile = 512*bits[tag]+128;
    unsigned dn = tile*(h/64)*(ei/64), bytes = 9*dn;
    uint8_t *weights = malloc(bytes);
    assert(weights);
    for (unsigned t=0; t<bytes; t+=tile) {
        for (unsigned k=0; k<tile-128; ++k)
            weights[t+k] = (uint8_t)(t/tile*7+k*23+k/5);
        for (unsigned k=tile-128; k<tile; k+=2) {
            weights[t+k]=0;
            weights[t+k+1]=tag==3 ? 0x10 : 0x24;
        }
    }
    int fd = open(name, O_CREAT|O_TRUNC|O_WRONLY, 0600);
    assert(fd>=0 && write(fd,weights,bytes)==bytes && !close(fd));
    free(weights);
    unsigned sizes[4] = {m*h,m*3,m*h,m};
    lean_object *a[4];
    for (unsigned i=0; i<4; ++i) {
        size_t n = sizes[i]*4;
        a[i]=lean_alloc_sarray(1,n,n);
        float *x=(float *)lean_sarray_cptr(a[i]);
        for (unsigned j=0; j<sizes[i]; ++j)
            x[j]=i==1 ? (float)((j+j/3)%3) : (float)((int)(j%11)-5)/8;
    }
    for (unsigned paged=0; paged<=1; ++paged) {
        lean_object *opened=linfer_bank_open(path,0,bytes,0,paged);
        assert(lean_io_result_is_ok(opened));
        uint64_t bank=lean_unbox_uint64(lean_io_result_get_value(opened));
        lean_dec(opened);
#define ROUTE(id) linfer_moe_routed(bank,0,bank,6*dn,tag,64,m,h,3,2,ei,a[0],a[1],a[2],a[3],id)
        assert(!unsetenv("LINFER_CUDA_EXPERTS"));
        lean_object *ref=ROUTE(0);
        assert(lean_io_result_is_ok(ref));
        const float *expected=(const float *)lean_sarray_cptr(lean_io_result_get_value(ref));
        assert(!setenv("LINFER_CUDA_EXPERTS","1",1));
        lean_object *bad=ROUTE(42);
        assert(!lean_io_result_is_ok(bad));
        lean_dec(bad);
        for (unsigned r=0; r<2; ++r) {
            lean_object *result=ROUTE(0);
            assert(lean_io_result_is_ok(result)==!paged);
            if (!paged) {
                const float *got=(const float *)lean_sarray_cptr(lean_io_result_get_value(result));
                for (unsigned j=0; j<m*h; ++j)
                    assert(fabsf(got[j]-expected[j])<=1.e-5f*(1.f+fabsf(expected[j])));
                assert(gpu.stats.routed_rows==4*m*(r+1));
                assert(gpu.stats.uploads==2 && gpu.stats.hits==gpu.stats.grouped_completed-2);
            } else assert(!gpu.lib);
            lean_dec(result);
        }
        lean_dec(ref);
        lean_object *closed=linfer_bank_close(bank);
        assert(lean_io_result_is_ok(closed) && !gpu.lib);
        lean_dec(closed);
#undef ROUTE
    }
    for (unsigned i=0; i<4; ++i) lean_dec(a[i]);
}

/* Requested experts without a budget are an error too. */
static void expert_budget(lean_object *path) {
    const char *saved = getenv("LINFER_CUDA_MIB");
    char keep[32];
    assert(saved && strlen(saved) < sizeof keep);
    strcpy(keep, saved);
    unsigned dn = 1664; /* fixture left by the last run(): HQ3, 64x64, 9 tiles */
    lean_object *opened = linfer_bank_open(path, 0, 9 * dn, 0, 0);
    assert(lean_io_result_is_ok(opened));
    uint64_t bank = lean_unbox_uint64(lean_io_result_get_value(opened));
    lean_dec(opened);
    size_t n[] = {64 * 4, 3 * 4, 64 * 4, 4};
    lean_object *a[4];
    for (int i = 0; i < 4; ++i) { a[i] = lean_alloc_sarray(1, n[i], n[i]); memset(lean_sarray_cptr(a[i]), 0, n[i]); }
    assert(!setenv("LINFER_CUDA_EXPERTS", "1", 1) && !unsetenv("LINFER_CUDA_MIB"));
    lean_object *r = linfer_moe_routed(bank, 0, bank, 6 * dn, 1, 64, 1, 64, 3, 2, 64, a[0], a[1], a[2], a[3], 0);
    assert(!lean_io_result_is_ok(r));
    lean_dec(r);
    assert(!setenv("LINFER_CUDA_MIB", keep, 1) && !unsetenv("LINFER_CUDA_EXPERTS"));
    for (int i = 0; i < 4; ++i) lean_dec(a[i]);
    lean_object *closed = linfer_bank_close(bank);
    assert(lean_io_result_is_ok(closed));
    lean_dec(closed);
}

/* A set but unusable budget is an error. It must not run on the CPU. */
static void budget_errors(lean_object *path) {
    const char *saved = getenv("LINFER_CUDA_MIB"), *bad[] = {"", "0", "00", "16x"};
    char keep[32];
    assert(saved && strlen(saved) < sizeof keep);
    strcpy(keep, saved);
    lean_object *opened = linfer_bank_open(path, 0, 4096, 0, 0);
    assert(lean_io_result_is_ok(opened));
    uint64_t bank = lean_unbox_uint64(lean_io_result_get_value(opened));
    lean_dec(opened);
    lean_object *x = lean_alloc_sarray(1, 256, 256);
    memset(lean_sarray_cptr(x), 0, 256);
#define GEMM() linfer_bank_gemm(0, bank, 0, 1, 1, 64, 64, 64, x)
    for (unsigned i = 0; i < sizeof bad / sizeof *bad; ++i) {
        assert(!setenv("LINFER_CUDA_MIB", bad[i], 1));
        lean_object *r = GEMM();
        assert(!lean_io_result_is_ok(r));
        lean_dec(r);
    }
    assert(!unsetenv("LINFER_CUDA_MIB"));
    lean_object *cpu = GEMM();
    assert(lean_io_result_is_ok(cpu) && !gpu.lib);
    lean_dec(cpu);
    assert(!setenv("LINFER_CUDA_MIB", keep, 1));
    lean_object *cuda = GEMM();
    assert(lean_io_result_is_ok(cuda) && gpu.stats.completed == 1);
    lean_dec(cuda);
#undef GEMM
    lean_dec(x);
    lean_object *closed = linfer_bank_close(bank);
    assert(lean_io_result_is_ok(closed) && !gpu.lib);
    lean_dec(closed);
}

int main(int argc, char **argv) {
    assert(argc==2 && dlsym(RTLD_DEFAULT,"linfer_test_driver"));
    lean_initialize_runtime_module();
    g_par_init=1;
    lean_object *path=lean_mk_string(argv[1]);
    for (unsigned tag=0; tag<4; ++tag) run(path,argv[1],tag,10,128,64);
    run(path,argv[1],0,1,2048,512);
    run(path,argv[1],1,2049,64,64);
    budget_errors(path);
    expert_budget(path);
    lean_dec(path);
    puts("PASS invalid CUDA budgets fail");
    puts("PASS grouped CUDA mock vs CPU, four formats, HQ2 decode and split HQ3 hit list");
    return 0;
}
