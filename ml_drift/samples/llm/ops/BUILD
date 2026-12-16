load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "llm_ops",
    srcs = glob(
        ["*.cc"],
        exclude = ["*_test.cc"],
    ),
    deps = [
        "//ml_drift/common:op_api",
        "//ml_drift/common:shape",
        "//ml_drift/common:tensor_handle",
        "//ml_drift/common:types",
        "//ml_drift/common/task:tensor_desc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
    ],
    alwayslink = 1,
)

cc_test(
    name = "update_kv_cache_test",
    srcs = ["update_kv_cache_test.cc"],
    deps = [
        ":llm_ops",  # build_cleaner: keep
        "//ml_drift/common:data_type",
        "//ml_drift/common:gpu_model_builder",
        "//ml_drift/common:op_attrs",
        "//ml_drift/common:shape",
        "//ml_drift/common:tensor_handle",
        "//ml_drift/common/task:gpu_operation",
        "//ml_drift/common/task:tensor_desc",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)
