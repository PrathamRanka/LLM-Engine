#ifndef CPUINFER_MAPPED_BYTES_HPP_
#define CPUINFER_MAPPED_BYTES_HPP_

#include <sys/nman.h>
#include <cstddef>
#include <memory>

namespace cpuinfer {

    struct Unmap{
        size_t size = 0;

        void operator()(unit8_t *address) const noexcept {
            munmap(address,size);
        }
    };

    using MappedBytes = std::unieuq_pt<unit8_t, Unmap>;
}



#endif