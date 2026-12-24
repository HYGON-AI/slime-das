# The default HCU image includes the Multi-Agent RL dependencies and loads
# project sources from /workspace/slime-das at runtime.
# scripts/build-docker-image.sh makes the pinned sf_b075 base available locally
# before running the build, using Skopeo when needed for the configured registry.
ARG REFERENCE_IMAGE=scratch
ARG BASE_IMAGE

FROM ${BASE_IMAGE} AS slime-qwen
LABEL org.opencontainers.image.title="Slime-Qwen" \
      com.slime-qwen.base-image-id="sha256:6cb0df6543fd2863e6097b0bd0546026cd3e8d9bb66bd066ed82311d3af7be29"

# Generate build checks and the distribution lock from the recipe itself.
RUN mkdir -p /opt/slime-qwen /tmp/sourcefind-input && \
    printf '%s\n' \
    '"""Keep the SGLang base-image distributions intact while adding missing ones."""' \
    '' \
    'from __future__ import annotations' \
    '' \
    'import json' \
    'import re' \
    'import sys' \
    'import zipfile' \
    'from email.parser import BytesParser' \
    'from importlib import metadata' \
    'from pathlib import Path' \
    '' \
    '' \
    'def canonical(name: str) -> str:' \
    '    return re.sub(r"[-_.]+", "-", name).lower()' \
    '' \
    '' \
    'def inventory() -> dict[str, list[str]]:' \
    '    versions: dict[str, set[str]] = {}' \
    '    for dist in metadata.distributions():' \
    '        name = dist.metadata.get("Name")' \
    '        if name:' \
    '            versions.setdefault(canonical(name), set()).add(dist.version)' \
    '    return {name: sorted(values) for name, values in sorted(versions.items())}' \
    '' \
    '' \
    'def check_wheels(directory: Path) -> None:' \
    '    installed = inventory()' \
    '    selected: set[str] = set()' \
    '    wheels = sorted(directory.glob("*.whl"))' \
    '    if not wheels:' \
    '        raise RuntimeError(f"No wheels found in {directory}")' \
    '    for wheel in wheels:' \
    '        with zipfile.ZipFile(wheel) as archive:' \
    '            records = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]' \
    '            if len(records) != 1:' \
    '                raise RuntimeError(f"Unexpected metadata in {wheel.name}")' \
    '            info = BytesParser().parsebytes(archive.read(records[0]))' \
    '        name = canonical(info["Name"])' \
    '        if name in installed:' \
    '            raise RuntimeError(f"{wheel.name} would replace existing {name}: {installed[name]}")' \
    '        if name in selected:' \
    '            raise RuntimeError(f"More than one wheel selected for {name}")' \
    '        selected.add(name)' \
    '        print(f"New dependency: {name}=={info['"'"'Version'"'"']}")' \
    '' \
    '' \
    'def check_paths(manifest: Path) -> None:' \
    '    site = Path("/usr/local/lib/python3.12/site-packages")' \
    '    required_absent = [' \
    '        "fla",' \
    '        "flash_linear_attention-0.5.2.dist-info",' \
    '        "fla_core-0.5.2.dist-info",' \
    '        "transformer_engine",' \
    '        "transformer_engine.libs",' \
    '        "transformer_engine-2.13.0+dtk2610.torch2110.2609232000.g87460e.dist-info",' \
    '        "apex",' \
    '        "apex-1.7.0+dtk2610.torch2110.2609211120.ge96586.dist-info",' \
    '        "nvdlfw_inspect",' \
    '        "nvdlfw_inspect-0.2.2.dist-info",' \
    '        "qwen_vl_utils",' \
    '        "qwen_vl_utils-0.0.14.dist-info",' \
    '    ]' \
    '    extensions = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]' \
    '    if not extensions or any(not re.fullmatch(r"[A-Za-z0-9_]+\.cpython-312-x86_64-linux-gnu\.so", n) for n in extensions):' \
    '        raise RuntimeError("Invalid or empty Apex extension manifest")' \
    '    existing = [str(site / name) for name in required_absent + extensions if (site / name).exists()]' \
    '    if existing:' \
    '        raise RuntimeError("Refusing to replace files in the SGLang base image: " + ", ".join(existing))' \
    '    print(f"Verified {len(required_absent)} package paths and {len(extensions)} Apex extensions are absent")' \
    '' \
    '' \
    'def main() -> None:' \
    '    action = sys.argv[1]' \
    '    path = Path(sys.argv[2])' \
    '    if action == "record":' \
    '        path.write_text(json.dumps(inventory(), indent=2, sort_keys=True) + "\n")' \
    '    elif action == "wheels":' \
    '        check_wheels(path)' \
    '    elif action == "paths":' \
    '        check_paths(path)' \
    '    elif action in {"verify", "verify-omegaconf"}:' \
    '        baseline = json.loads(path.read_text())' \
    '        current = inventory()' \
    '        if action == "verify-omegaconf":' \
    '            if baseline.get("omegaconf") != ["2.4.0"] or current.get("omegaconf") != ["2.3.1"]:' \
    '                raise RuntimeError("Unexpected OmegaConf versions in the base or runtime image")' \
    '            baseline["omegaconf"] = ["2.3.1"]' \
    '        changed = {name: (versions, current.get(name)) for name, versions in baseline.items()' \
    '                   if current.get(name) != versions}' \
    '        if changed:' \
    '            raise RuntimeError(f"SGLang base distributions changed: {changed}")' \
    '        print(f"Verified all {len(baseline)} SGLang base distributions match the expected versions")' \
    '    else:' \
    '        raise SystemExit(f"Unknown action: {action}")' \
    '' \
    '' \
    'if __name__ == "__main__":' \
    '    main()' > /opt/slime-qwen/check-base.py && \
    printf '%s\n' \
    _apex_gpu_direct_storage.cpython-312-x86_64-linux-gnu.so \
    _apex_nccl_allocator.cpython-312-x86_64-linux-gnu.so \
    amp_C.cpython-312-x86_64-linux-gnu.so \
    apex_C.cpython-312-x86_64-linux-gnu.so \
    bnp.cpython-312-x86_64-linux-gnu.so \
    distributed_adam_cuda.cpython-312-x86_64-linux-gnu.so \
    distributed_lamb_cuda.cpython-312-x86_64-linux-gnu.so \
    fast_multihead_attn.cpython-312-x86_64-linux-gnu.so \
    focal_loss_cuda.cpython-312-x86_64-linux-gnu.so \
    fused_adam_cuda.cpython-312-x86_64-linux-gnu.so \
    fused_bias_swiglu.cpython-312-x86_64-linux-gnu.so \
    fused_dense_cuda.cpython-312-x86_64-linux-gnu.so \
    fused_index_mul_2d.cpython-312-x86_64-linux-gnu.so \
    fused_lamb_cuda.cpython-312-x86_64-linux-gnu.so \
    fused_layer_norm_cuda.cpython-312-x86_64-linux-gnu.so \
    fused_rotary_positional_embedding.cpython-312-x86_64-linux-gnu.so \
    fused_weight_gradient_mlp_cuda.cpython-312-x86_64-linux-gnu.so \
    generic_scaled_masked_softmax_cuda.cpython-312-x86_64-linux-gnu.so \
    group_norm_cuda.cpython-312-x86_64-linux-gnu.so \
    mlp_cuda.cpython-312-x86_64-linux-gnu.so \
    nccl_p2p_cuda.cpython-312-x86_64-linux-gnu.so \
    peer_memory_cuda.cpython-312-x86_64-linux-gnu.so \
    permutation_search_cuda.cpython-312-x86_64-linux-gnu.so \
    scaled_masked_softmax_cuda.cpython-312-x86_64-linux-gnu.so \
    scaled_softmax_cuda.cpython-312-x86_64-linux-gnu.so \
    scaled_upper_triang_masked_softmax_cuda.cpython-312-x86_64-linux-gnu.so \
    syncbn.cpython-312-x86_64-linux-gnu.so \
    transducer_joint_cuda.cpython-312-x86_64-linux-gnu.so \
    transducer_loss_cuda.cpython-312-x86_64-linux-gnu.so \
    xentropy_cuda.cpython-312-x86_64-linux-gnu.so > /opt/slime-qwen/apex.list && \
    printf '%s\n' \
    '6338f585a05fa79fe760011a3997cb0869e6482f4a9b43bb4cffa24acb33f561 https://pypi.sourcefind.cn/das_nightly/dtk2610/+f/633/8f585a05fa79f/torch_memory_saver-0.0.10+dtk2610.torch2110.2611061514.g902608-cp312-cp312-manylinux_2_35_x86_64.whl tms/torch_memory_saver-0.0.10+dtk2610.torch2110.2611061514.g902608-cp312-cp312-manylinux_2_35_x86_64.whl' \
    '3d701d14e9a8828f1edd28bb70b725908b34277cdd72cf7d6a83f94dadc6b6a0 https://pypi.sourcefind.cn/open/pypi/+f/3d7/01d14e9a8828f/omegaconf-2.3.1-py3-none-any.whl slime/overrides/omegaconf-2.3.1-py3-none-any.whl' \
    'ec0a1fecfeecb6754ead86ac5d98a91188ea8836172ede54ca02c09bfc46b7ce https://pypi.sourcefind.cn/das_nightly/dtk2610/+f/ec0/a1fecfeecb675/apex-1.7.0+dtk2610.torch2110.2609211120.ge96586-cp312-cp312-manylinux_2_28_x86_64.whl sourcefind/overlay/apex-1.7.0+dtk2610.torch2110.2609211120.ge96586-cp312-cp312-manylinux_2_28_x86_64.whl' \
    '5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761 https://pypi.sourcefind.cn/open/pypi/+f/5e8/30c85bad3d0d3/fla_core-0.5.2-py3-none-any.whl sourcefind/overlay/fla_core-0.5.2-py3-none-any.whl' \
    'dcf405d81f5426393b59037097aa700d0f4a841465d5028d5aa543f4502f2400 https://pypi.sourcefind.cn/open/pypi/+f/dcf/405d81f542639/flash_linear_attention-0.5.2-py3-none-any.whl sourcefind/overlay/flash_linear_attention-0.5.2-py3-none-any.whl' \
    '8a4dc2814c5a4cd19ae304170b9bfa514538ef3c3eb243a45a82404ec3cb279d https://pypi.sourcefind.cn/open/pypi/+f/8a4/dc2814c5a4cd1/nvdlfw_inspect-0.2.2-py3-none-any.whl sourcefind/overlay/nvdlfw_inspect-0.2.2-py3-none-any.whl' \
    '5e28657bfd031e56bd447c5901b58ddfc3835285ed100f4c56580e0ade054e96 https://pypi.sourcefind.cn/open/pypi/+f/5e2/8657bfd031e56/qwen_vl_utils-0.0.14-py3-none-any.whl sourcefind/overlay/qwen_vl_utils-0.0.14-py3-none-any.whl' \
    '28516c5e070d83b9baaa165c60d7a7e53abe78351c1ebd3b8644e7ecbbc8cedc https://pypi.sourcefind.cn/das_nightly/dtk2610/+f/285/16c5e070d83b9/transformer_engine-2.13.0+dtk2610.torch2110.2609232000.g87460e-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl sourcefind/overlay/transformer_engine-2.13.0+dtk2610.torch2110.2609232000.g87460e-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' \
    'f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b https://pypi.sourcefind.cn/open/pypi/+f/f22/4469b41682949/antlr4-python3-runtime-4.9.3.tar.gz sourcefind/sdists/antlr4-python3-runtime-4.9.3.tar.gz' \
    '3dd8fd84eb46dc30bee1e23eaab8d8fb5a7f507347b23e5f38ad9675c84f40d3 https://pypi.sourcefind.cn/open/pypi/+f/3dd/8fd84eb46dc30/pylatexenc-2.10.tar.gz sourcefind/sdists/pylatexenc-2.10.tar.gz' \
    '721200f2f0e9960f2ca9dc3a2a706b201f5f75d812c158f059cbbe29eeafbdb8 https://pypi.sourcefind.cn/open/pypi/+f/721/200f2f0e9960f/absl_py-2.5.1-py3-none-any.whl sourcefind/training/absl_py-2.5.1-py3-none-any.whl' \
    '3b80f409bef00941a9755c5524071ce2f72eaa4520f4bc35b33869cde024ccbd https://pypi.sourcefind.cn/open/pypi/+f/3b8/0f409bef00941/codetiming-1.4.0-py3-none-any.whl sourcefind/training/codetiming-1.4.0-py3-none-any.whl' \
    '67073e15955400952c6565cc3e707c554a4eea2e428946f7a4c162fab9bd9bcf https://pypi.sourcefind.cn/open/pypi/+f/670/73e1595540095/gitdb-4.0.12-py3-none-any.whl sourcefind/training/gitdb-4.0.12-py3-none-any.whl' \
    'd66b0832aa8755c1a84892937282df0befb16c97e5a64aeebd68be9c5e323f53 https://pypi.sourcefind.cn/open/pypi/+f/d66/b0832aa8755c1/gitpython-3.2.1-py3-none-any.whl sourcefind/training/gitpython-3.2.1-py3-none-any.whl' \
    'a3ff35b4ea6794e4c83d993016f4bde4ac35797ebe7a08f30e83ed9341880331 https://pypi.sourcefind.cn/open/pypi/+f/a3f/f35b4ea6794e4/hydra_core-1.3.5-py3-none-any.whl sourcefind/training/hydra_core-1.3.5-py3-none-any.whl' \
    'f80390747a2a0ff2ba54da074ce4f862f72a6685f608cd2637b646a6d83993f5 https://pypi.sourcefind.cn/open/pypi/+f/f80/390747a2a0ff2/markdown-3.11.2-py3-none-any.whl sourcefind/training/markdown-3.11.2-py3-none-any.whl' \
    'e8ce0d9e07e892bf971fbff5e6eee330f6a66fd022666c99828a0000c788079f https://pypi.sourcefind.cn/open/pypi/+f/e8c/e0d9e07e892bf/mathruler-0.1.0-py3-none-any.whl sourcefind/training/mathruler-0.1.0-py3-none-any.whl' \
    '5c7c007c2eb13bb2d0ce9bd6b313537024d0a7fad52179ff367635eafe5cd4cd https://pypi.sourcefind.cn/open/pypi/+f/5c7/c007c2eb13bb2/mbridge-0.15.1-py3-none-any.whl sourcefind/training/mbridge-0.15.1-py3-none-any.whl' \
    '6f5b5612f2f4bd08caa49baa70fc5f875fc7da701a5385c13e244eea6b8114dd https://pypi.sourcefind.cn/open/pypi/+f/6f5/b5612f2f4bd08/pyvers-0.2.3-py3-none-any.whl sourcefind/training/pyvers-0.2.3-py3-none-any.whl' \
    'c106e05d5a61449cf6ba9a1e650227ecfb141590d2a98412103ff35d89fc7b2f https://pypi.sourcefind.cn/open/pypi/+f/c10/6e05d5a61449c/smmap-5.0.3-py3-none-any.whl sourcefind/training/smmap-5.0.3-py3-none-any.whl' \
    '7279316dcb6bd5bc391d623dea841531299cde1887310e8133bc34a996d32255 https://pypi.sourcefind.cn/open/pypi/+f/727/9316dcb6bd5bc/tensorboard-2.21.0-py3-none-any.whl sourcefind/training/tensorboard-2.21.0-py3-none-any.whl' \
    'ef687163c24185ae9754ed5650eb5bc4d84ff257aabdc33f0cc6f74d8ba54530 https://pypi.sourcefind.cn/open/pypi/+f/ef6/87163c24185ae/tensorboard_data_server-0.7.2-py3-none-manylinux_2_31_x86_64.whl sourcefind/training/tensorboard_data_server-0.7.2-py3-none-manylinux_2_31_x86_64.whl' \
    '343cf19838f6cb6be9db28d164338a399c269171854a6d688cb42f82be796e1c https://pypi.sourcefind.cn/open/pypi/+f/343/cf19838f6cb6b/tensordict-0.13.0-cp312-cp312-manylinux_2_28_x86_64.whl sourcefind/training/tensordict-0.13.0-cp312-cp312-manylinux_2_28_x86_64.whl' \
    '52b940fbbe0e00fb21cabddf528449d1bec5bfb0d0823b7487b15f951658ee33 https://pypi.sourcefind.cn/open/pypi/+f/52b/940fbbe0e00fb/torchdata-0.11.0-py3-none-any.whl sourcefind/training/torchdata-0.11.0-py3-none-any.whl' \
    '325b2d0bd88be6eda5db10542499bad3710927f2569c81a84dc5eeaffc76825c https://pypi.sourcefind.cn/open/pypi/+f/325/b2d0bd88be6ed/wandb-0.28.0-py3-none-manylinux_2_28_x86_64.whl sourcefind/training/wandb-0.28.0-py3-none-manylinux_2_28_x86_64.whl' \
    '6392e50c78460ba618e5b21f08a71f59c99ce99cdc6cf6e3dd7e6ccca8754fab https://pypi.sourcefind.cn/open/pypi/+f/639/2e50c78460ba6/werkzeug-3.1.9-py3-none-any.whl sourcefind/training/werkzeug-3.1.9-py3-none-any.whl' \
    '284d59c4656e5a0421ff691402074bd5847049d50410535764a2c522a47095bc https://pypi.sourcefind.cn/open/pypi/+f/284/d59c4656e5a04/bracex-3.2.2-py3-none-any.whl v3/wheels/bracex-3.2.2-py3-none-any.whl' \
    'ba85ff49b5b7e0f1b16d07b35a05e39ce92c1a7116a7ed1a271c76393323cd07 https://pypi.sourcefind.cn/open/pypi/+f/ba8/5ff49b5b7e0f1/connectrpc-0.12.1-py3-none-any.whl v3/wheels/connectrpc-0.12.1-py3-none-any.whl' \
    'fae437d0de051c633e6854260d94c178d7155711387375b5a447b326efdda065 https://pypi.sourcefind.cn/open/pypi/+f/fae/437d0de051c63/e2b-2.63.0-py3-none-any.whl v3/wheels/e2b-2.63.0-py3-none-any.whl' \
    'c648ecf56b3ffdb6d91469580850f4691f019cb2c925405e776ad36b761204f1 https://pypi.sourcefind.cn/open/pypi/+f/c64/8ecf56b3ffdb6/e2b_dockerfile_utils-0.1.1-py3-none-any.whl v3/wheels/e2b_dockerfile_utils-0.1.1-py3-none-any.whl' \
    '0e25f1462b23c9cb82d9eb02e28bc706dac2a68cb457c6a0d74d63c8a2a5d0e6 https://pypi.sourcefind.cn/open/pypi/+f/0e2/5f1462b23c9cb/h2-4.4.1-py3-none-any.whl v3/wheels/h2-4.4.1-py3-none-any.whl' \
    '858ac0b02280fa582b5080d68db0899c62a80375e0e5413a74970c5e518b6986 https://pypi.sourcefind.cn/open/pypi/+f/858/ac0b02280fa58/hpack-4.2.0-py3-none-any.whl v3/wheels/hpack-4.2.0-py3-none-any.whl' \
    'b03380493a519fce58ea5af42e4a42317bf9bd425596f7a0835ffce80f1a42e5 https://pypi.sourcefind.cn/open/pypi/+f/b03/380493a519fce/hyperframe-6.1.0-py3-none-any.whl v3/wheels/hyperframe-6.1.0-py3-none-any.whl' \
    '7f8e30403f3dd8bfe3afcdcbc6e61066d3f2e714167507b9c26eb385ec399353 https://pypi.sourcefind.cn/open/pypi/+f/7f8/e30403f3dd8bf/mdit_py_plugins-0.7.0-py3-none-any.whl v3/wheels/mdit_py_plugins-0.7.0-py3-none-any.whl' \
    '68dca0caa0b1d1b8474ee54efb98eeb33f548d28bb246113caac45125da7b9c3 https://pypi.sourcefind.cn/open/pypi/+f/68d/ca0caa0b1d1b8/memray-1.20.0-cp312-cp312-manylinux_2_26_x86_64.manylinux_2_28_x86_64.whl v3/wheels/memray-1.20.0-cp312-cp312-manylinux_2_26_x86_64.manylinux_2_28_x86_64.whl' \
    '2aba52a2d017487901cb4b8a7983e64a7bd369128c2ca86cafa4dd03da31012e https://pypi.sourcefind.cn/open/pypi/+f/2ab/a52a2d0174879/protobuf_py-0.6.0-py3-none-any.whl v3/wheels/protobuf_py-0.6.0-py3-none-any.whl' \
    'ccddb3a74691fc03c24c598940da3c5dfeb4b1df122b02ec095fd72373706003 https://pypi.sourcefind.cn/open/pypi/+f/ccd/db3a74691fc03/protobuf_py_ext-0.6.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl v3/wheels/protobuf_py_ext-0.6.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl' \
    '699662fca52a1595a1ed9c169816b7654c0b28308b9284091e96bbc79b8e408f https://pypi.sourcefind.cn/open/pypi/+f/699/662fca52a1595/pyqwest-0.12.0-cp311-abi3-manylinux_2_28_x86_64.whl v3/wheels/pyqwest-0.12.0-cp311-abi3-manylinux_2_28_x86_64.whl' \
    '8d551e212b0a7723b005eca9c5ad268b98c4bbe3b8e530303bbf1b3c62a0ea63 https://pypi.sourcefind.cn/open/pypi/+f/8d5/51e212b0a7723/straw_queue-0.1.2-cp312-cp312-manylinux_2_28_x86_64.whl v3/wheels/straw_queue-0.1.2-cp312-cp312-manylinux_2_28_x86_64.whl' \
    '98f07d4e7f9c95b468092ad4595d27890740670f2f60d4f80baf6d559a5fa34e https://pypi.sourcefind.cn/open/pypi/+f/98f/07d4e7f9c95b4/sunabako-0.1.2-py3-none-manylinux_2_28_x86_64.whl v3/wheels/sunabako-0.1.2-py3-none-manylinux_2_28_x86_64.whl' \
    '267375fd402dc8d981457212efa71f0e3365fd17bba144ba9bb3ed7563cb374a https://pypi.sourcefind.cn/open/pypi/+f/267/375fd402dc8d9/textual-8.2.8-py3-none-any.whl v3/wheels/textual-8.2.8-py3-none-any.whl' \
    '952bab83c75c233836007a69550a3a8753cf06964c1eb3b84ff11ad5bff1c272 https://pypi.sourcefind.cn/open/pypi/+f/952/bab83c75c2338/wcmatch-11.2-py3-none-any.whl v3/wheels/wcmatch-11.2-py3-none-any.whl' \
    '89fda02002dc0ac90ae177bb2f381a78b73aae329753bffb9276cfbdbfd20dc3 https://pypi.sourcefind.cn/open/pypi/+f/89f/da02002dc0ac9/openai_agents-0.4.2-py3-none-any.whl v3/wheels/openai_agents-0.4.2-py3-none-any.whl' \
    '666edb5009503e1047c9d60346a756f94b261f05cc2625f23d41c728ffc484d0 https://pypi.sourcefind.cn/open/pypi/+f/666/edb5009503e10/mcp-1.30.0-py3-none-any.whl v3/wheels/mcp-1.30.0-py3-none-any.whl' \
    '6f6762661949411031f5fcda9593f586e6ce8340f0ba88921a0f2ef7a81eb9a3 https://pypi.sourcefind.cn/open/pypi/+f/6f6/7626619494110/griffe-1.15.0-py3-none-any.whl v3/wheels/griffe-1.15.0-py3-none-any.whl' \
    '06cfc2e92399bf46eda78a65cd0e2203d29ebbeede78b4ab0a5922f749ce1492 https://pypi.sourcefind.cn/open/pypi/+f/06c/fc2e92399bf46/types_requests-2.33.0.20261030-py3-none-any.whl v3/wheels/types_requests-2.33.0.20261030-py3-none-any.whl' \
    '0ac1c9fe3c0afad2e0ebb25a934a59f4c7823b60792691f779fad2c5568830fc https://pypi.sourcefind.cn/open/pypi/+f/0ac/1c9fe3c0afad2/httpx_sse-0.4.3-py3-none-any.whl v3/wheels/httpx_sse-0.4.3-py3-none-any.whl' \
    '64dee438fed052b52e4f98f76c5790513235efaa1ef7f3f2192c392cd7c91b65 https://pypi.sourcefind.cn/open/pypi/+f/64d/ee438fed052b5/websockets-15.0.1-cp312-cp312-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_17_x86_64.manylinux2014_x86_64.whl v3/wheels/websockets-15.0.1-cp312-cp312-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_17_x86_64.manylinux2014_x86_64.whl' > /tmp/sourcefind-input/locked-files && \
    printf '%s\n' \
    'from concurrent.futures import ThreadPoolExecutor' \
    'import hashlib' \
    'from pathlib import Path' \
    'import shutil' \
    'from urllib.request import urlopen' \
    '' \
    '' \
    'root = Path("/tmp/sourcefind-input")' \
    'files = root / "files"' \
    '' \
    '' \
    'def download(row):' \
    '    checksum, url, relative_path = row.split()' \
    '    target = files / relative_path' \
    '    target.parent.mkdir(parents=True, exist_ok=True)' \
    '    with urlopen(url, timeout=120) as source, target.open("wb") as destination:' \
    '        shutil.copyfileobj(source, destination, 1024 * 1024)' \
    '    with target.open("rb") as source:' \
    '        actual = hashlib.file_digest(source, "sha256").hexdigest()' \
    '    if actual != checksum:' \
    '        raise ValueError(f"{relative_path}: expected {checksum}, got {actual}")' \
    '    print(f"{checksum}  {relative_path}", flush=True)' \
    '' \
    '' \
    'rows = (root / "locked-files").read_text().splitlines()' \
    'print(f"Downloading {len(rows)} locked Python distributions from SourceFind", flush=True)' \
    'with ThreadPoolExecutor(max_workers=6) as pool:' \
    '    list(pool.map(download, rows))' > /tmp/sourcefind-input/download.py

RUN python3 -B /opt/slime-qwen/check-base.py record /opt/slime-qwen/base-versions.json && \
    python3 -B /opt/slime-qwen/check-base.py paths /opt/slime-qwen/apex.list && \
    (python3 -m pip check > /opt/slime-qwen/base-pip-check.txt 2>&1 || true) && \
    python3 /tmp/sourcefind-input/download.py

# Preserve the reference image's FlashAttention compatibility fix.
RUN python3 -m pip install --no-index --no-deps --no-cache-dir /tmp/sourcefind-input/files/sourcefind/overlay/*.whl && \
    te_utils=/usr/local/lib/python3.12/site-packages/transformer_engine/pytorch/attention/dot_product_attention/utils.py && \
    echo "87e3cabb4d449ee6e352030108189ae7587aebc170f393639c7fdf39e3863985  $te_utils" | sha256sum -c - && \
    sed -i 's/^    max_version = PkgVersion("2\.8\.3")$/    max_version = PkgVersion("2.9.3")/' "$te_utils" && \
    echo "e3b04f9f299bdecfd69e254f25d46f35665a374fbe794694eea46e909cddab62  $te_utils" | sha256sum -c - && \
    while IFS= read -r extension || [ -n "$extension" ]; do \
        test -f "/usr/local/lib/python3.12/site-packages/$extension" || \
          { echo "Missing Apex extension: $extension" >&2; exit 1; }; \
    done < /opt/slime-qwen/apex.list

RUN mkdir -p /opt/slime-qwen/wheels && \
    cp /tmp/sourcefind-input/files/sourcefind/training/*.whl /opt/slime-qwen/wheels/ && \
    python3 -m pip wheel --no-index --no-deps --no-build-isolation --no-cache-dir \
        --wheel-dir /opt/slime-qwen/wheels /tmp/sourcefind-input/files/sourcefind/sdists/*.tar.gz && \
    python3 -B /opt/slime-qwen/check-base.py wheels /opt/slime-qwen/wheels && \
    python3 -m pip install --no-index --no-deps --no-cache-dir /opt/slime-qwen/wheels/*.whl && \
    python3 -B /opt/slime-qwen/check-base.py verify /opt/slime-qwen/base-versions.json

# Slime pins OmegaConf 2.3.1, which also satisfies Hydra and ModelOpt. This is
# the sole base-package change in this stage; verify all other versions below.
RUN install -D -m 644 /tmp/sourcefind-input/files/slime/overrides/omegaconf-2.3.1-py3-none-any.whl \
        /opt/slime-qwen/overrides/omegaconf-2.3.1-py3-none-any.whl && \
    python3 -m pip install --no-index --no-deps --no-cache-dir --force-reinstall /opt/slime-qwen/overrides/omegaconf-2.3.1-py3-none-any.whl && \
    python3 -B /opt/slime-qwen/check-base.py verify-omegaconf /opt/slime-qwen/base-versions.json && \
    (python3 -m pip check > /opt/slime-qwen/final-pip-check.txt 2>&1 || true)

RUN mkdir -p /opt/sglang-wheel && \
    ln -s /usr/local/lib/python3.12/site-packages /opt/sglang-wheel/python

ENV SLIME_ROOT=/workspace/slime-das \
    MEGATRON_LM_ROOT=/workspace/slime-das/3rdparty/Megatron-LM-das/3rdparty/Megatron-LM \
    MEGATRON_BRIDGE_ROOT=/workspace/slime-das/3rdparty/Megatron-bridge-das/3rdparty/Megatron-Bridge \
    SGLANG_ROOT=/opt/sglang-wheel \
    SLIME_ALLOW_NUMPY_2=1 \
    NO_VCS_VERSION=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/slime-das/3rdparty/slime:/workspace/slime-das:/workspace/slime-das/3rdparty/Megatron-LM-das:/workspace/slime-das/3rdparty/Megatron-LM-das/3rdparty/Megatron-LM:/workspace/slime-das/3rdparty/Megatron-bridge-das:/workspace/slime-das/3rdparty/Megatron-bridge-das/3rdparty/Megatron-Bridge/src:/workspace/slime-das/3rdparty/Megatron-bridge-das/hcu_megatron_bridge/src:/usr/local

# The mounted workspace contains the slime-das checkout and training data.
WORKDIR /workspace

FROM slime-qwen AS tms

RUN python3 -m pip install --no-index --no-deps --force-reinstall \
        /tmp/sourcefind-input/files/tms/torch_memory_saver-*.whl

FROM tms AS hcu

# Install Agents SDK and its compatible MCP and WebSockets into system Python.
RUN mkdir -p /opt/slime-v040-offline-wheels \
 && cp /tmp/sourcefind-input/files/v3/wheels/*.whl /opt/slime-v040-offline-wheels/ \
 && python3 -m pip install --no-cache-dir --no-index --no-deps /opt/slime-v040-offline-wheels/*.whl \
 && python3 -c 'from agents import Agent, Runner; from openai import __version__; assert __version__ == "2.6.1"' \
 && rm -rf /tmp/sourcefind-input

# The mounted checkout can be owned by the host user.
RUN git config --system --add safe.directory /workspace/slime-das && \
    git config --system --add safe.directory /workspace/slime-das/3rdparty/slime

LABEL org.opencontainers.image.title="Slime HCU"

# Compatibility target for existing build commands.
FROM hcu AS multi-agent

# The Coding Agent still bundles the reference image's training source trees.
FROM ${REFERENCE_IMAGE} AS reference

FROM hcu AS coding-candidate
LABEL com.slime-qwen.reference-image-id="sha256:48dd92b7fc64e173ae01a63dafd49905eed9d85e03782078f98134aec384f854"
COPY --from=reference /opt/Megatron-LM-das/ /opt/Megatron-LM-das/
COPY --from=reference /opt/Megatron-bridge-das/ /opt/Megatron-bridge-das/
COPY coding/candidate-files.tar.gz coding/candidate-manifest.json coding/verify_candidate.py /tmp/
RUN python /tmp/verify_candidate.py && rm /tmp/candidate-files.tar.gz
COPY coding/coding-agent-source-linux.tar.gz /tmp/agent-source.tar.gz
COPY coding/check-dependencies.py /tmp/check-agent-dependencies.py
RUN mkdir -p /opt/slime-coding-agent && \
    tar xzf /tmp/agent-source.tar.gz -C /opt/slime-coding-agent && \
    rm /tmp/agent-source.tar.gz && \
    sed -i 's/0\.0\.10+das\.dtk2610\.torch2110/0.0.10+dtk2610.torch2110.2611061514.g902608/' /tmp/check-agent-dependencies.py && \
    python /tmp/check-agent-dependencies.py
ENV SLIME_ROOT=/opt/slime-coding-agent \
    MEGATRON_LM_ROOT=/opt/Megatron-LM-das/3rdparty/Megatron-LM \
    MEGATRON_BRIDGE_ROOT=/opt/Megatron-bridge-das/3rdparty/Megatron-Bridge
ENV PYTHONPATH=/opt/slime-coding-agent:/opt/Megatron-LM-das:/opt/Megatron-LM-das/3rdparty/Megatron-LM:/opt/Megatron-bridge-das:/opt/Megatron-bridge-das/3rdparty/Megatron-Bridge/src:/opt/Megatron-bridge-das/hcu_megatron_bridge/src:/usr/local
WORKDIR /opt/slime-coding-agent

FROM coding-candidate AS coding-agent
COPY coding/sglang_router_rs.abi3.so /usr/local/lib/python3.12/site-packages/sglang_router/sglang_router_rs.abi3.so
