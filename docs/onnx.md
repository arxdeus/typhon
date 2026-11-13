# Calling ONNX Runtime from a Typhon library

A Typhon library (`typhon build -release -lib`, Android `.so`, iOS `.dylib`) can call ONNX Runtime (ORT) through its plain C API. On macOS arm64 with ORT 1.31.1 (`ORT_API_VERSION` 31), a 2-layer MLP run from a Typhon `.dylib` driven by Python `ctypes` matches Python `onnxruntime` bit for bit. The cost of one `ort_run` call (batch 2x4) is about 8 us CPU, the same as the Python binding.

## The C API from Typhon

`OrtGetApiBase()->GetApi(ORT_API_VERSION)` returns an `OrtApi*`, a struct of function pointers. Read slot `i` as `Ptr[cobj](api)[i]` and call it through a `Function[[...], R]` cast. The slot index is the field order in `onnxruntime_c_api.h` and is fixed per API version (the struct is append-only). Compute it with `offsetof(OrtApi, X) / 8`. For version 31: GetErrorMessage 2, CreateEnv 3, CreateSession 7, Run 9, CreateSessionOptions 10, CreateTensorWithDataAsOrtValue 49, GetTensorMutableData 51, CreateCpuMemoryInfo 69, ReleaseEnv 92, ReleaseStatus 93, ReleaseMemoryInfo 94, ReleaseSession 95, ReleaseValue 96, ReleaseSessionOptions 100.

Request the API version you generated the table for. ORT returns a null table if the runtime is older.

Every call returns `OrtStatus*` (null means success). Check it, read `GetErrorMessage`, then call `ReleaseStatus`.

```python
from C import OrtGetApiBase() -> cobj
base = OrtGetApiBase()                       # OrtApiBase { GetApi, GetVersionString }
api = Function[[u32], cobj](Ptr[cobj](base)[0])(u32(31))
create_env = Function[[i32, cobj, Ptr[cobj]], cobj](Ptr[cobj](api)[3])
```

## Stateful exported library

```python
sessions = Dict[int, Session]()

@export
def ort_load(path: cobj) -> int: ...          # returns a handle, -1 on error

@export
def ort_run(h: int, inp: Ptr[float32], rows: int, cols: int, out: Ptr[float32], m: int) -> int: ...

@export
def ort_free(h: int) -> int: ...
```

Globals such as the session table persist across calls from the host language. Build and call:

```sh
typhon build -release -lib -o libmodel.dylib model.py \
  "-linker-flags=-L<ort>/lib -lonnxruntime -Wl,-rpath,<ort>/lib"
```

```python
lib = ctypes.CDLL("./libmodel.dylib")
h = lib.ort_load(b"model.onnx")
lib.ort_run(h, x.ctypes.data, 2, 4, out.ctypes.data, 6)
```

## Link vs dlopen

* **Link**: pass `-linker-flags="-L<dir> -lonnxruntime"` and declare `from C import OrtGetApiBase() -> cobj`. The library records `@rpath/libonnxruntime.1.dylib` (macOS) or `libonnxruntime.so` (Android), so the loader must find ORT next to it.
* **dlopen**: no link-time dependency. Use `from internal.dlopen import dlopen, dlsym`, then `h = dlopen("/path/libonnxruntime.dylib")` and `dlsym(h, "OrtGetApiBase", Function[[], cobj])()`. The rest is identical. This is useful when the ORT path is only known at runtime.

## Android and iOS

Both the Android arm64 emulator (API 35) and the iOS arm64 simulator work with the same code. The `OrtApi` slots listed above are identical for API 30 and 31.

**Binaries**

* Android: Maven Central `com.microsoft.onnxruntime:onnxruntime-android`. The AAR is a zip containing `jni/<abi>/libonnxruntime.so` (arm64-v8a is about 34 MB) and `headers/`.
* iOS: the CocoaPods `onnxruntime-c` archive contains `onnxruntime.xcframework` and `Headers/`. The newest iOS pod may lag the desktop release (1.30.0, API 30, at the time of writing), so request the matching API version with `GetApi(30)`. The framework binary is a **static archive** and is linked into your image.

**Build**

```sh
typhon build -release -lib -target android-arm64 -o libmodel.so model_android.py   # dlopen("libonnxruntime.so")
typhon build -release -lib -target ios-sim-arm64 -o libmodel.dylib model_ios.py \
  "-linker-flags=-F<pod>/onnxruntime.xcframework/ios-arm64_x86_64-simulator -framework onnxruntime -framework Foundation -framework CoreML -framework Network -framework Accelerate -framework UIKit -lc++ -lz"
```

For a device, use `-target ios-arm64` with the `ios-arm64` slice.

**Android** uses dlopen. The Typhon `.so` (about 6 MB, no ORT dependency) and `libonnxruntime.so` go side by side into the APK under `jniLibs/<abi>/`, and `dlopen("libonnxruntime.so")` by bare name resolves through the app's native library path. Linking with `-lonnxruntime` (DT_NEEDED) also works.

**iOS** cannot dlopen a loose dylib inside an app, and `onnxruntime.framework` is static, so link it. The extra frameworks above are required by the CoreML and networking parts of the archive. Missing ones show up as undefined symbols such as `_OBJC_CLASS_$_UIDevice` or `_nw_path_*`. In an app, link the archive into the app binary once and package the Typhon code as an embedded framework or a static library, following Apple's signing rules.

**Size.** The stock `libonnxruntime.so` is large because it contains every operator kernel. A model that only needs a few operators can use an ORT **minimal build** (`--minimal_build` with `--include_ops_by_config`). It requires converting the model to ORT format (`python -m onnxruntime.tools.convert_onnx_models_to_ort`, which also produces the operator config) and building ORT from source for each ABI.

## Threading and memory

* `OrtSession::Run` is thread-safe, so one session can be shared by several threads. Typhon exports register calling threads with the GC. Keep the session table single-writer or guard it with a lock.
* `CreateTensorWithDataAsOrtValue` wraps the caller's buffer without copying. Release the tensor before returning from the exported function. Never let ORT hold a pointer to GC memory beyond a call: the GC does not scan ORT's buffers.
* Output tensors created by `Run` (when you pass null outputs) belong to you. Copy the data out with `GetTensorMutableData`, then call `ReleaseValue`.
* Release order: values, session, memory info, env.

## Replacing weights at session creation

ORT's on-device training packages lag far behind the inference packages and are being retired upstream. To update a model's weights on device, keep the `.onnx` as a plain inference graph and override its initializers when you create the session: train with Typhon's `torch` port, save the `state_dict`, then create the session from the original `.onnx` with one `SessionOptions` `AddInitializer(name, OrtValue)` call per trained tensor. No file is rewritten, and recreating a session takes about a millisecond for small models.

Export with `torch.onnx.export(..., opset_version=17, do_constant_folding=False, keep_initializers_as_inputs=False, dynamo=False)`, so that initializer names equal the `state_dict` keys.

Caveats:

* The exporter deduplicates initializers with equal values. In a freshly initialized model, BatchNorm `running_mean` and `bias` are both zero, so several tensors can share one initializer and cannot be overridden separately. Export with unique random values, map names by value, and then write the real weights back.
* With any graph optimization above `ORT_DISABLE_ALL`, overrides of tensors that ORT constant-folds or fuses (for example Conv+BatchNorm fusion) are silently dropped. Use `ORT_DISABLE_ALL` when overriding.
* Wrong dtypes, wrong shapes and unknown names are accepted silently, and the original weight is used. Validate name, dtype and shape against the graph before calling `AddInitializer`.
* `AddInitializer` does not copy. The `OrtValue` and its buffer must stay alive until the session is released.

If you need graph optimizations, rewrite the initializers into the `.onnx` bytes and load that file instead.
