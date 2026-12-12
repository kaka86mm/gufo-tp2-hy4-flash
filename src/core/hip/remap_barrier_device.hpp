#ifndef GUFO_CORE_HIP_REMAP_BARRIER_DEVICE_HPP_
#define GUFO_CORE_HIP_REMAP_BARRIER_DEVICE_HPP_

namespace gufo::mem {

/// Lets mem::RemapBarrier wait for the whole device (hipDeviceSynchronize)
/// and flush its translations (FlushTranslations()) before a remapped
/// address is used. The page pool installs it for the process.
void InstallRemapBarrierDevice() noexcept;

/// Makes the device drop the address translations it cached for this
/// process: the kernel driver ioctls behind hipFree and behind hipMalloc of
/// a 4 MiB block each flush the process's GPU TLB, whatever other processes
/// run (e.g. gufo-embed on gfx1151).
bool FlushTranslations() noexcept;

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_REMAP_BARRIER_DEVICE_HPP_
