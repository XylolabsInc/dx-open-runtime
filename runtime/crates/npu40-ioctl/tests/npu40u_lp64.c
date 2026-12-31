// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
#include <linux/ioctl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint16_t version[4];
    uint8_t spare0[8];
    uint32_t product;
    uint8_t spare1[12];
    uint16_t peer_abi;
} HostIdentity;

typedef struct {
    uint16_t version[4];
    uint8_t spare0[16];
    uint32_t revision;
    uint32_t spare1;
    uint32_t pages;
    uint8_t release[12];
    uint32_t spare2[12];
} DeviceIdentity;

typedef struct { uint64_t bytes, address; } Grant;
typedef struct { uint64_t address; } Reclaim;
typedef struct { uint8_t *pointer; uint64_t length, offset, address; } Copy;
typedef struct { const uint8_t *pointer; uint64_t length, offset; uint16_t group, lane; uint32_t area; } Local;
typedef struct { uint16_t group, lane; } Select;
typedef struct __attribute__((packed)) { uint64_t timeout_ms; Select select; } Completion;
typedef struct __attribute__((packed)) { uint64_t generation; Select select; uint8_t granted; } Lease;

_Static_assert(sizeof(void *) == 8, "LP64 pointer");
_Static_assert(offsetof(HostIdentity, product) == 16 && offsetof(HostIdentity, peer_abi) == 32, "host fields");
_Static_assert(offsetof(DeviceIdentity, revision) == 24 && offsetof(DeviceIdentity, pages) == 32
    && offsetof(DeviceIdentity, release) == 36, "device fields");
_Static_assert(offsetof(Copy, length) == 8 && offsetof(Copy, offset) == 16 && offsetof(Copy, address) == 24, "copy fields");
_Static_assert(offsetof(Local, area) == 28, "area field");
_Static_assert(offsetof(Completion, select) == 8 && offsetof(Lease, granted) == 12, "lease fields");
_Static_assert(_IOR('H', 0, HostIdentity) == 0x80244800 && _IOR('R', 19, DeviceIdentity) == 0x80605213, "identity requests");
_Static_assert(_IOWR('R', 2, Grant) == 0xc0105202 && _IOW('R', 3, Reclaim) == 0x40085203, "grant requests");
_Static_assert(_IOW('R', 4, Copy) == 0x40205204 && _IOWR('R', 5, Copy) == 0xc0205205
    && _IOW('R', 6, Local) == 0x40205206, "write and read requests");
_Static_assert(_IOW('R', 7, Select) == 0x40045207 && _IOW('R', 8, Completion) == 0x400c5208, "execution requests");
_Static_assert(_IOWR('R', 12, Lease) == 0xc00d520c && _IOW('R', 13, Select) == 0x4004520d, "lease requests");
int main(void) { puts("The C layouts declared here give the 11 request numbers that the runtime uses. The header of an installed driver was not read."); }
