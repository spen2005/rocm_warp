// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hsa/hsa.h>

namespace wp::hip_graph_hsa {
struct EventSlot {
    enum { Reserved, Executing, Cancelled };
    EventSlot* next {};
    hsa_signal_t signal {};
    int state {Reserved};
};
struct EventCursor {
    EventSlot sentinel {};
    EventSlot* head {};
};
}
