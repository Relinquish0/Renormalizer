set pagination off
set confirm off
set debuginfod enabled off
set print thread-events off
set disable-randomization off
python
import gdb, os, json
class SeedBreakpoint(gdb.Breakpoint):
    def __init__(self):
        super().__init__('for_random_seed_put', internal=True)
        self.silent = True
    def stop(self):
        # ABI verified for the exact SHA256-pinned x86-64 Intel executable:
        # RANDOM_SEED uses 64 bits, passed as two 32-bit words through RDI.
        ptr = int(gdb.parse_and_eval('$rdi'))
        seeds = [int(os.environ['SPADE_RNG_SEED_1']), int(os.environ['SPADE_RNG_SEED_2'])]
        assert all(0 < s < 2147483001 for s in seeds)
        payload = b''.join(s.to_bytes(4, 'little', signed=True) for s in seeds)
        inferior = gdb.selected_inferior()
        before = list(int.from_bytes(inferior.read_memory(ptr+4*i,4).tobytes(),'little',signed=True) for i in range(2))
        inferior.write_memory(ptr,payload)
        assert inferior.read_memory(ptr,8).tobytes() == payload
        with open('rng_seed.json','w') as out:
            json.dump({'status':'injected','original_seed_words':before,'seed_words':seeds,'binary_sha256':os.environ['SPADE_BINARY_SHA256'],'seed_identity':os.environ['SPADE_SEED_IDENTITY'],'scope':'Only initial Fortran RANDOM_SEED input replaced; installed binary and dynamics equations unchanged.'},out,indent=2)
        self.enabled=False
        return False
SeedBreakpoint()
end
run
