/* Pre-spawn dedicated WebGPU worker bridged purely via SharedArrayBuffer + Atomics.waitAsync. */
function gdftWebgpuWorkerMain() {
    'use strict';
    let ctrlI32, ctrlF64, ctrlU8, cmdU32, dataU8;
    let device = null;
    let shaderMod = null;
    let pipelines = {};
    let uploadScratch = null;
    let buffers = new Map();
    let dummyBuf = null;
    let dotPartialsBuf = null;
    let uniformSlab = null;
    let uniformMirror = null;
    let uniformU32 = null;
    let stagingBuf = null;
    let stagingCap = 0;
    let mp2OsBuf = null, mp2SsBuf = null, mp2Cap = 0;

    function writeStr(off, cap, s) {
        const enc = new TextEncoder().encode(s || "");
        const n = Math.min(enc.length, cap - 1);
        ctrlU8.set(enc.subarray(0, n), off);
        ctrlU8[off + n] = 0;
    }

    function getBuf(id) {
        if (!id) return dummyBuf;
        return buffers.get(id) || dummyBuf;
    }

    function ensureStaging(bytes) {
        const need = Math.max(256, (bytes + 255) & ~255);
        if (stagingBuf && stagingCap >= need) return stagingBuf;
        if (stagingBuf) stagingBuf.destroy();
        stagingBuf = device.createBuffer({
            size: need,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        stagingCap = need;
        return stagingBuf;
    }

    function ensureMp2Bufs(npairs) {
        const need = Math.max(256, ((npairs * 4) + 255) & ~255);
        if (mp2OsBuf && mp2Cap >= need) return;
        if (mp2OsBuf) mp2OsBuf.destroy();
        if (mp2SsBuf) mp2SsBuf.destroy();
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        mp2OsBuf = device.createBuffer({ size: need, usage });
        mp2SsBuf = device.createBuffer({ size: need, usage });
        mp2Cap = need;
    }

    function wg1d(n, bs) {
        const g = Math.ceil(n / bs);
        if (g <= 65535) return [Math.max(1, g), 1, 1];
        const gx = 65535;
        const gy = Math.ceil(g / gx);
        return [gx, gy, 1];
    }

    function destroyAll() {
        try {
            for (const b of buffers.values()) b.destroy();
            buffers.clear();
            if (dummyBuf) dummyBuf.destroy();
            if (dotPartialsBuf) dotPartialsBuf.destroy();
            if (uniformSlab) uniformSlab.destroy();
            if (stagingBuf) stagingBuf.destroy();
            if (mp2OsBuf) mp2OsBuf.destroy();
            if (mp2SsBuf) mp2SsBuf.destroy();
            if (device) device.destroy();
        } catch {}
        pipelines = {};
        shaderMod = null;
        uploadScratch = null;
        dummyBuf = null; dotPartialsBuf = null; uniformSlab = null; stagingBuf = null; stagingCap = 0;
        mp2OsBuf = null; mp2SsBuf = null; mp2Cap = 0; device = null;
    }

    async function handleInit(wgslLen) {
        try {
            destroyAll();
            const wgslBytes = new Uint8Array(wgslLen);
            wgslBytes.set(dataU8.subarray(0, wgslLen));
            const wgsl = new TextDecoder().decode(wgslBytes);

            if (!navigator.gpu) throw new Error('navigator.gpu is not available');
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
            if (!adapter) throw new Error('Failed to acquire WebGPU adapter');

            const lim = adapter.limits;
            const reqLimits = {};
            if (lim.maxBufferSize) reqLimits.maxBufferSize = lim.maxBufferSize;
            if (lim.maxStorageBufferBindingSize) reqLimits.maxStorageBufferBindingSize = lim.maxStorageBufferBindingSize;
            if (lim.maxComputeWorkgroupStorageSize) reqLimits.maxComputeWorkgroupStorageSize = lim.maxComputeWorkgroupStorageSize;
            if (lim.maxStorageBuffersPerShaderStage) reqLimits.maxStorageBuffersPerShaderStage = Math.min(lim.maxStorageBuffersPerShaderStage, 12);

            device = await adapter.requestDevice({ requiredLimits: reqLimits });
            shaderMod = device.createShaderModule({ code: wgsl });
            const ci = await shaderMod.getCompilationInfo();
            const errs = ci.messages.filter((m) => m.type === 'error');
            if (errs.length) {
                throw new Error('WGSL compile error: ' + errs.map((e) => 'L' + e.lineNum + ': ' + e.message).join('; '));
            }
            const eager = ['gdft_sgemm_tiled', 'gdft_sgemm_vec4', 'gdft_dgemm_df64'];
            const built = await Promise.all(eager.map((entryPoint) =>
                device.createComputePipelineAsync({ layout: 'auto', compute: { module: shaderMod, entryPoint } })
            ));
            for (let i = 0; i < eager.length; i++) pipelines[eager[i]] = built[i];

            dummyBuf = device.createBuffer({
                size: 64,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
            });
            dotPartialsBuf = device.createBuffer({
                size: 256,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            });
            const UNIFORM_SLAB = 2 * 1024 * 1024;
            uniformSlab = device.createBuffer({
                size: UNIFORM_SLAB,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
            });
            uniformMirror = new ArrayBuffer(UNIFORM_SLAB);
            uniformU32 = new Uint32Array(uniformMirror);

            const ai = adapter.info || {};
            const name = [ai.vendor, ai.architecture, ai.description || ai.device].filter(Boolean).join(' ') || 'WebGPU Device';
            writeStr(256, 128, name);
            ctrlF64[4] = Number(device.limits.maxBufferSize || (256 * 1024 * 1024));
            ctrlF64[5] = Number(device.limits.maxStorageBufferBindingSize || (128 * 1024 * 1024));
            ctrlI32[4] = Number(device.limits.maxComputeInvocationsPerWorkgroup || 256);
            ctrlI32[5] = adapter.features && adapter.features.has('shader-f16') ? 1 : 0;

            Atomics.store(ctrlI32, 0, 1);
            Atomics.notify(ctrlI32, 0);
        } catch (e) {
            writeStr(512, 256, String(e && e.message ? e.message : e));
            Atomics.store(ctrlI32, 0, -1);
            Atomics.notify(ctrlI32, 0);
        }
    }

    async function handleExec(wordCount, syncKind, bufId, offset, bytes, npairs) {
        try {
            let enc = null;
            let uOff = 0;
            const UNIFORM_LIMIT = 2 * 1024 * 1024 - 512;

            function ensureEnc() {
                if (!enc) enc = device.createCommandEncoder();
                return enc;
            }
            function flushEnc() {
                if (!enc) return;
                if (uOff > 0) device.queue.writeBuffer(uniformSlab, 0, uniformMirror, 0, uOff);
                device.queue.submit([enc.finish()]);
                enc = null;
                uOff = 0;
            }
            function allocUniform(wordsU32) {
                if (uOff > UNIFORM_LIMIT) flushEnc();
                const off = uOff;
                const base = off >> 2;
                for (let i = 0; i < wordsU32.length; i++) uniformU32[base + i] = wordsU32[i];
                uOff += 256;
                return { buffer: uniformSlab, offset: off, size: Math.max(16, wordsU32.length * 4) };
            }
            function dispatch(pipeName, bufs, uWords, gx, gy, gz, bIdx, uIdx) {
                let pipe = pipelines[pipeName];
            if (!pipe) {
                pipe = device.createComputePipeline({ layout: 'auto', compute: { module: shaderMod, entryPoint: pipeName } });
                pipelines[pipeName] = pipe;
            }
                const uRes = allocUniform(uWords);
                const entries = [];
                for (let i = 0; i < bufs.length; i++) {
                    entries.push({ binding: bIdx ? bIdx[i] : i, resource: { buffer: bufs[i] } });
                }
                entries.push({ binding: uIdx !== undefined ? uIdx : bufs.length, resource: uRes });
                const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
                const pass = ensureEnc().beginComputePass();
                pass.setPipeline(pipe);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(gx, gy, gz);
                pass.end();
            }

            const t0 = performance.now();
            let pos = 0;
            while (pos < wordCount) {
                const hdr = cmdU32[pos++];
                const op = hdr & 0xffff;
                const nw = hdr >>> 16;
                const end = pos + nw;
                if (op === 1) {
                    const id = cmdU32[pos];
                    const sz = cmdU32[pos + 1] + cmdU32[pos + 2] * 4294967296;
                    const aligned = Math.max(16, Math.ceil(sz / 4) * 4);
                    buffers.set(id, device.createBuffer({
                        size: aligned,
                        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
                    }));
                } else if (op === 2) {
                    const id = cmdU32[pos];
                    flushEnc();
                    const b = buffers.get(id);
                    if (b) { b.destroy(); buffers.delete(id); }
                } else if (op === 3) {
                    const id = cmdU32[pos];
                    const sz = cmdU32[pos + 1] + cmdU32[pos + 2] * 4294967296;
                    const aligned = Math.ceil(sz / 4) * 4;
                    if (aligned > 0) ensureEnc().clearBuffer(getBuf(id), 0, aligned);
                } else if (op === 4) {
                    const dstId = cmdU32[pos];
                    const dstOff = cmdU32[pos + 1] + cmdU32[pos + 2] * 4294967296;
                    const srcId = cmdU32[pos + 3];
                    const srcOff = cmdU32[pos + 4] + cmdU32[pos + 5] * 4294967296;
                    const sz = cmdU32[pos + 6] + cmdU32[pos + 7] * 4294967296;
                    const aligned = Math.ceil(sz / 4) * 4;
                    if (aligned > 0) ensureEnc().copyBufferToBuffer(getBuf(srcId), srcOff, getBuf(dstId), dstOff, aligned);
                } else if (op === 5) {
                    const aId = cmdU32[pos], bId = cmdU32[pos + 1], cId = cmdU32[pos + 2];
                    const m = cmdU32[pos + 3], n = cmdU32[pos + 4], k = cmdU32[pos + 5];
                    const lda = cmdU32[pos + 6], ldb = cmdU32[pos + 7], ldc = cmdU32[pos + 8];
                    const aOff = cmdU32[pos + 9], bOff = cmdU32[pos + 10], cOff = cmdU32[pos + 11];
                    const sa = cmdU32[pos + 12], sb = cmdU32[pos + 13], sc = cmdU32[pos + 14];
                    const batch = cmdU32[pos + 15], ta = cmdU32[pos + 16], tb = cmdU32[pos + 17];
                    const alphaU = cmdU32[pos + 18], betaU = cmdU32[pos + 19];
                    const useVec4 = (ta === 0) && ((m & 63) === 0) && ((n & 63) === 0) && ((k & 15) === 0) &&
                                    ((lda & 3) === 0) && ((ldb & 3) === 0) && ((ldc & 3) === 0) &&
                                    ((aOff & 3) === 0) && ((bOff & 3) === 0) && ((cOff & 3) === 0) &&
                                    ((sa & 3) === 0) && ((sb & 3) === 0) && ((sc & 3) === 0);
                    const pipeName = useVec4 ? 'gdft_sgemm_vec4' : 'gdft_sgemm_tiled';
                    const gx = Math.ceil(n / 64), gy = Math.ceil(m / 64);
                    for (let b0 = 0; b0 < batch; b0 += 65535) {
                        const bc = Math.min(65535, batch - b0);
                        dispatch(pipeName, [getBuf(aId), getBuf(bId), getBuf(cId)],
                            [m, n, k, lda, ldb, ldc, aOff + b0 * sa, bOff + b0 * sb, cOff + b0 * sc,
                             sa, sb, sc, bc, ta, tb, 0, alphaU, betaU, 0, 0],
                            gx, gy, bc);
                    }
                } else if (op === 6) {
                    const kind = cmdU32[pos], aId = cmdU32[pos + 1], bId = cmdU32[pos + 2], cId = cmdU32[pos + 3];
                    const n = cmdU32[pos + 4], alphaU = cmdU32[pos + 5];
                    const u = [n, alphaU, 0, 0];
                    if (kind === 0) {
                        const [gx, gy, gz] = wg1d(n, 256);
                        dispatch('gdft_axpy', [getBuf(aId), getBuf(bId)], u, gx, gy, gz, [0, 1], 3);
                    } else if (kind === 1) {
                        const [gx, gy, gz] = wg1d(n, 256);
                        dispatch('gdft_scale', [getBuf(aId)], u, gx, gy, gz, [0], 3);
                    } else if (kind === 2) {
                        const [gx, gy, gz] = wg1d(n, 256);
                        dispatch('gdft_hadamard', [getBuf(aId), getBuf(bId), getBuf(cId)], u, gx, gy, gz);
                    } else if (kind === 3) {
                        const [gx, gy, gz] = wg1d(n, 256);
                        dispatch('gdft_inv_sqrt', [getBuf(aId), getBuf(bId)], u, gx, gy, gz, [0, 1], 3);
                    } else if (kind === 4) {
                        dispatch('gdft_reduce_dot', [getBuf(aId), getBuf(bId), dotPartialsBuf], u, 64, 1, 1);
                    }
                } else if (op === 7) {
                    const kind = cmdU32[pos], inId = cmdU32[pos + 1], outId = cmdU32[pos + 2];
                    const d0 = cmdU32[pos + 3], d1 = cmdU32[pos + 4], d2 = cmdU32[pos + 5];
                    const d3 = cmdU32[pos + 6], d4 = cmdU32[pos + 7], f0U = cmdU32[pos + 8];
                    const u = [d0, d1, d2, d3, d4, f0U, 0, 0];
                    const bufs = [getBuf(inId), getBuf(outId)];
                    if (kind === 0) dispatch('gdft_sym_unpack', bufs, u, Math.ceil(d0 / 16), Math.ceil(d0 / 16), d1);
                    else if (kind === 1) dispatch('gdft_sym_pack', bufs, u, Math.ceil(((d0 * (d0 + 1)) / 2) / 256), d1, 1);
                    else if (kind === 2) dispatch('gdft_transpose_pni', bufs, u, Math.ceil(d2 / 16), Math.ceil(d1 / 16), d0);
                    else if (kind === 3) dispatch('gdft_transpose_onv', bufs, u, Math.ceil(d1 / 16), Math.ceil(d2 / 16), d0);
                    else if (kind === 4) dispatch('gdft_transpose_pin', bufs, u, Math.ceil(d1 / 16), Math.ceil(d2 / 16), d0);
                    else if (kind === 5) dispatch('gdft_pack_r_batch', bufs, u, Math.ceil(d2 / 16), Math.ceil(d0 / 16), d1);
                    else if (kind === 6) dispatch('gdft_unpack_half_batch', bufs, u, Math.ceil(d3 / 16), Math.ceil(d0 / 16), d1);
                    else if (kind === 7) dispatch('gdft_symmetrize_add_t', bufs, u, Math.ceil(d0 / 16), Math.ceil(d0 / 16), 1);
                    else if (kind === 8) dispatch('gdft_reduce_sum_sym', bufs, u, Math.ceil(d0 / 16), Math.ceil(d0 / 16), 1);
                    else if (kind === 9) { const [gx, gy, gz] = wg1d(d1, 256); dispatch('gdft_reduce_sum_axis0', bufs, u, gx, gy, gz); }
                } else if (op === 8) {
                    const kind = cmdU32[pos];
                    const kId = cmdU32[pos + 1], pijId = cmdU32[pos + 2], eoId = cmdU32[pos + 3], evId = cmdU32[pos + 4];
                    const o0Id = cmdU32[pos + 5], o1Id = cmdU32[pos + 6];
                    const d0 = cmdU32[pos + 7], d1 = cmdU32[pos + 8], d2 = cmdU32[pos + 9];
                    const d3 = cmdU32[pos + 10], d4 = cmdU32[pos + 11], d5 = cmdU32[pos + 12];
                    const u = [d0, d1, d2, d3, d4, d5, 0, 0];
                    if (kind === 0) {
                        ensureMp2Bufs(d1);
                        dispatch('gdft_mp2_e2_reduce', [getBuf(kId), getBuf(pijId), getBuf(eoId), getBuf(evId), mp2OsBuf, mp2SsBuf], u, d1, 1, 1);
                    } else if (kind === 1) {
                        const np = (d0 === d2) ? ((d1 * (d1 + 1)) / 2) : (d1 * d3);
                        ensureMp2Bufs(d5 + np);
                        dispatch('gdft_mp2_e2_block', [getBuf(kId), getBuf(eoId), getBuf(evId), o0Id ? getBuf(o0Id) : mp2OsBuf, o1Id ? getBuf(o1Id) : mp2SsBuf], u, np, 1, 1, [0, 2, 3, 4, 5], 6);
                    } else if (kind === 2) {
                        dispatch('gdft_mp2_pair_amp', [getBuf(kId), getBuf(eoId), getBuf(evId), getBuf(o0Id), getBuf(o1Id)], u, Math.ceil(d4 / 16), Math.ceil(d4 / 16), d1 * d3, [0, 2, 3, 4, 5], 6);
                    } else if (kind === 3) {
                        dispatch('gdft_mp2_pair_amp_sym', [getBuf(kId), getBuf(eoId), getBuf(evId), getBuf(o0Id), getBuf(o1Id)], u, Math.ceil(d5 / 16), Math.ceil(d5 / 16), d1 * d3, [0, 2, 3, 4, 5], 6);
                    }
                } else if (op === 9) {
                    const phi = cmdU32[pos], dx = cmdU32[pos + 1], dy = cmdU32[pos + 2], dz = cmdU32[pos + 3];
                    const xm = cmdU32[pos + 4], rho = cmdU32[pos + 5], grad = cmdU32[pos + 6];
                    const n = cmdU32[pos + 7], np = cmdU32[pos + 8], isGga = cmdU32[pos + 9];
                    dispatch('gdft_xc_rho_grad', [getBuf(phi), getBuf(dx), getBuf(dy), getBuf(dz), getBuf(xm), getBuf(rho), getBuf(grad)], [n, np, isGga, 0], Math.ceil(np / 256), 1, 1);
                } else if (op === 10) {
                    const kind = cmdU32[pos];
                    const phi = cmdU32[pos + 1], dx = cmdU32[pos + 2], dy = cmdU32[pos + 3], dz = cmdU32[pos + 4];
                    const wr = cmdU32[pos + 5], wgx = cmdU32[pos + 6], wgy = cmdU32[pos + 7], wgz = cmdU32[pos + 8];
                    const o0 = cmdU32[pos + 9], o1 = cmdU32[pos + 10];
                    const n = cmdU32[pos + 11], np = cmdU32[pos + 12], isGga = cmdU32[pos + 13];
                    const gx = Math.ceil(np / 16), gy = Math.ceil(n / 16);
                    if (kind === 0) {
                        dispatch('gdft_xc_weight_phi', [getBuf(phi), getBuf(dx), getBuf(wr), getBuf(wgx), getBuf(o0)], [n, np, isGga, 0], gx, gy, 1, [0, 1, 2, 3, 4], 6);
                        if (isGga) dispatch('gdft_xc_weight_phi', [getBuf(dy), getBuf(dz), getBuf(wgy), getBuf(wgz), getBuf(o0)], [n, np, isGga, 1], gx, gy, 1, [0, 1, 2, 3, 4], 6);
                    } else {
                        dispatch('gdft_xc_weight_phi_t', [getBuf(phi), getBuf(dx), getBuf(wr), getBuf(wgx), getBuf(o0), getBuf(o1)], [n, np, isGga, 0], gx, gy, 1);
                        if (isGga) dispatch('gdft_xc_weight_phi_t', [getBuf(dy), getBuf(dz), getBuf(wgy), getBuf(wgz), getBuf(o0), getBuf(o1)], [n, np, isGga, 1], gx, gy, 1);
                    }
                } else if (op === 11) {
                    const eo = cmdU32[pos], ev = cmdU32[pos + 1], tx = cmdU32[pos + 2], jm = cmdU32[pos + 3];
                    const ka = cmdU32[pos + 4], kb = cmdU32[pos + 5], apb = cmdU32[pos + 6], amb = cmdU32[pos + 7];
                    const cnt = cmdU32[pos + 8], nocc = cmdU32[pos + 9], nvirt = cmdU32[pos + 10];
                    const hasJ = cmdU32[pos + 11], paired = cmdU32[pos + 12], writeAmb = cmdU32[pos + 13], exxU = cmdU32[pos + 14];
                    const [gx, gy, gz] = wg1d(cnt * nocc * nvirt, 256);
                    dispatch('gdft_td_mo_assemble', [getBuf(eo), getBuf(ev), getBuf(tx), getBuf(jm), getBuf(ka), getBuf(kb), getBuf(apb), getBuf(amb)], [cnt, nocc, nvirt, hasJ, paired, writeAmb, exxU, 0], gx, gy, gz);
                } else if (op === 12) {
                    const aId = cmdU32[pos], bId = cmdU32[pos + 1], oId = cmdU32[pos + 2];
                    const n = cmdU32[pos + 3], k = cmdU32[pos + 4], alphaU = cmdU32[pos + 5];
                    const nt = (n + 3) >>> 2;
                    dispatch('gdft_sym_dot_rows', [getBuf(aId), getBuf(bId), getBuf(oId)], [n, k, alphaU, 0], (nt * (nt + 1)) / 2, 1, 1);
                } else if (op === 13) {
                    const aId = cmdU32[pos], bId = cmdU32[pos + 1], cId = cmdU32[pos + 2];
                    const m = cmdU32[pos + 3], n = cmdU32[pos + 4], k = cmdU32[pos + 5];
                    const lda = cmdU32[pos + 6], ldb = cmdU32[pos + 7], ldc = cmdU32[pos + 8];
                    const aOff = cmdU32[pos + 9], bOff = cmdU32[pos + 10], cOff = cmdU32[pos + 11];
                    dispatch('gdft_dgemm_df64', [getBuf(aId), getBuf(bId), getBuf(cId)],
                        [m, n, k, lda, ldb, ldc, aOff, bOff, cOff, 0, 0, 0, 1, 0, 0, 0, 0x3f800000, 0, 0, 0],
                        Math.ceil(n / 32), Math.ceil(m / 32), 1);
                }
                pos = end;
            }

            if (syncKind === 2) {
                const aligned = Math.ceil(bytes / 4) * 4;
                const st = ensureStaging(aligned);
                ensureEnc().copyBufferToBuffer(getBuf(bufId), offset, st, 0, aligned);
                flushEnc();
                await st.mapAsync(GPUMapMode.READ, 0, aligned);
                const mapped = new Uint8Array(st.getMappedRange(0, aligned));
                dataU8.set(mapped.subarray(0, bytes), 0);
                st.unmap();
            } else if (syncKind === 3) {
                const st = ensureStaging(256);
                ensureEnc().copyBufferToBuffer(dotPartialsBuf, 0, st, 0, 256);
                flushEnc();
                await st.mapAsync(GPUMapMode.READ, 0, 256);
                const f32 = new Float32Array(st.getMappedRange(0, 256));
                let s = 0.0;
                for (let i = 0; i < 64; i++) s += f32[i];
                st.unmap();
                ctrlF64[2] = s;
            } else if (syncKind === 4) {
                const sz = Math.ceil((npairs * 4) / 4) * 4;
                const st = ensureStaging(sz * 2);
                ensureEnc().copyBufferToBuffer(mp2OsBuf, 0, st, 0, sz);
                ensureEnc().copyBufferToBuffer(mp2SsBuf, 0, st, sz, sz);
                flushEnc();
                await st.mapAsync(GPUMapMode.READ, 0, sz * 2);
                const f32 = new Float32Array(st.getMappedRange(0, sz * 2));
                let eos = 0.0, ess = 0.0;
                for (let i = 0; i < npairs; i++) { eos += f32[i]; ess += f32[npairs + i]; }
                st.unmap();
                ctrlF64[2] = eos;
                ctrlF64[3] = ess;
            } else {
                flushEnc();
                if (syncKind === 1) await device.queue.onSubmittedWorkDone();
            }
            ctrlF64[1] = (performance.now() - t0) * 1e6;
            Atomics.store(ctrlI32, 0, 1);
            Atomics.notify(ctrlI32, 0);
        } catch (e) {
            writeStr(512, 256, String(e && e.message ? e.message : e));
            Atomics.store(ctrlI32, 0, -1);
            Atomics.notify(ctrlI32, 0);
        }
    }

    function handleUpload(bufId, offset, bytes) {
        try {
            if (!uploadScratch || uploadScratch.byteLength < bytes) {
                uploadScratch = new Uint8Array(Math.max(bytes, 65536));
            }
            uploadScratch.set(dataU8.subarray(0, bytes), 0);
            device.queue.writeBuffer(getBuf(bufId), offset, uploadScratch, 0, bytes);
            Atomics.store(ctrlI32, 0, 1);
            Atomics.notify(ctrlI32, 0);
        } catch (e) {
            writeStr(512, 256, String(e && e.message ? e.message : e));
            Atomics.store(ctrlI32, 0, -1);
            Atomics.notify(ctrlI32, 0);
        }
    }

    async function mainLoop() {
        while (true) {
            if (typeof Atomics.waitAsync === 'function') {
                const w = Atomics.waitAsync(ctrlI32, 1, 0);
                if (w.async) await w.value;
            } else {
                while (Atomics.load(ctrlI32, 1) === 0) await new Promise((r) => setTimeout(r, 0));
            }
            const req = Atomics.exchange(ctrlI32, 1, 0);
            if (req === 1) {
                await handleInit(ctrlI32[2]);
            } else if (req === 2) {
                await handleExec(ctrlI32[2], ctrlI32[3], ctrlI32[4], ctrlF64[4], ctrlI32[5], ctrlI32[6]);
            } else if (req === 3) {
                handleUpload(ctrlI32[2], ctrlF64[4], ctrlI32[5]);
            } else if (req === 4) {
                destroyAll();
                Atomics.store(ctrlI32, 0, 1);
                Atomics.notify(ctrlI32, 0);
            } else if (req === 5) {
                destroyAll();
                self.close();
                return;
            }
        }
    }

    self.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'boot') {
            ctrlI32 = new Int32Array(m.ctrlSab);
            ctrlF64 = new Float64Array(m.ctrlSab);
            ctrlU8 = new Uint8Array(m.ctrlSab);
            cmdU32 = new Uint32Array(m.cmdSab);
            dataU8 = new Uint8Array(m.dataSab);
            self.postMessage({ type: 'ready' });
            void mainLoop();
        }
    };
}

if ((typeof ENVIRONMENT_IS_PTHREAD === 'undefined' || !ENVIRONMENT_IS_PTHREAD) && typeof navigator !== 'undefined' && navigator.gpu && typeof Worker !== 'undefined' && typeof SharedArrayBuffer !== 'undefined') {
    Module.disposeWebGPU = function() {
        var pre = globalThis.__gdftWgpuPrewarmed;
        if (!pre) return;
        globalThis.__gdftWgpuPrewarmed = null;
        try {
            Atomics.store(pre.ctrlI32, 1, 5);
            Atomics.notify(pre.ctrlI32, 1);
        } catch (e) {}
        try { pre.worker.terminate(); } catch (e) {}
        try { URL.revokeObjectURL(pre.url); } catch (e) {}
    };
    Module.preRun = Module.preRun || [];
    Module.preRun.push(function() {
        if (Module.enableWebGPU === false) return;
        if (globalThis.__gdftWgpuPrewarmed) return;
        addRunDependency('gdft_webgpu_worker');
        var DATA_BYTES = 16 * 1024 * 1024;
        var ctrlSab = new SharedArrayBuffer(4096);
        var cmdSab = new SharedArrayBuffer(512 * 1024);
        var dataSab = new SharedArrayBuffer(DATA_BYTES);
        var blob = new Blob(['(' + gdftWebgpuWorkerMain.toString() + ')();'], { type: 'application/javascript' });
        var url = URL.createObjectURL(blob);
        var w = new Worker(url);
        var done = false;
        function finish(ok) {
            if (done) return;
            done = true;
            if (ok) {
                globalThis.__gdftWgpuPrewarmed = {
                    worker: w, url: url, ctrlSab: ctrlSab, cmdSab: cmdSab, dataSab: dataSab,
                    ctrlI32: new Int32Array(ctrlSab), ctrlF64: new Float64Array(ctrlSab),
                    ctrlU8: new Uint8Array(ctrlSab), cmdU32: new Uint32Array(cmdSab),
                    dataU8: new Uint8Array(dataSab), dataCap: DATA_BYTES
                };
            } else {
                try { w.terminate(); URL.revokeObjectURL(url); } catch (e) {}
            }
            removeRunDependency('gdft_webgpu_worker');
        }
        w.addEventListener('message', function onReady(ev) {
            if (ev.data && ev.data.type === 'ready') {
                w.removeEventListener('message', onReady);
                finish(true);
            }
        });
        w.addEventListener('error', function() { finish(false); });
        w.postMessage({ type: 'boot', ctrlSab: ctrlSab, cmdSab: cmdSab, dataSab: dataSab });
        setTimeout(function() { finish(false); }, 5000);
    });
}
