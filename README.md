# arrow-compute-typed

Native compute kernels exposed as a standalone WASI P2 component, no
arrow:core dependency. Workaround-D shape: typed values cross the WIT
boundary, the Rust side wraps them in arrow-rs arrays, dispatches to
the canonical arrow-rs kernel, and serializes the result back out.

Same trade-off as
[arrow-ipc-typed](https://github.com/zacharywhitley/arrow-ipc-typed):
loses zero-copy, gains compose-anywhere — kernels become native-speed
without waiting for cross-component resource sharing.

## Surface (MVP)

`arrow:compute-typed/compute`:

- `binary-int64` / `binary-float64`: element-wise add / sub / mul / div
- `scalar-int64` / `scalar-float64`: array OP scalar
- `compare-int64` / `compare-float64`: element-wise eq / ne / lt / le / gt / ge → bool
- `compare-int64-scalar` / `compare-float64-scalar`: array OP scalar → bool
- `agg-int64` / `agg-float64`: sum / min / max / mean → option
- `count-int64` / `count-float64`: count of non-null cells

`null` propagates: every kernel treats a `None` input cell as a null
and follows arrow-rs's standard null-propagation semantics.

## Build

```
bash scripts/build.sh
```

Produces `build/arrow-compute-typed.component.wasm`.

## License

Apache-2.0
