# Build rules to inject Apple Frameworks

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "CoreFoundation",
    linkopts = ["-framework CoreFoundation"],
)

cc_library(
    name = "Foundation",
    linkopts = ["-framework Foundation"],
)

cc_library(
    name = "IOKit",
    linkopts = ["-framework IOKit"],
)

cc_library(
    name = "Metal",
    linkopts = ["-framework Metal"],
)

cc_library(
    name = "QuartzCore",
    linkopts = ["-framework QuartzCore"],
)

cc_library(
    name = "XCTest",
    linkopts = ["-framework XCTest"],
)
