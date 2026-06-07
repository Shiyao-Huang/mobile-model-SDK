import Foundation

#if canImport(Darwin)
import Darwin
#endif

/// Probes device memory and recommends inference parameters.
public final class DeviceMemoryProbe: Sendable {

    public enum Tier: Int, Sendable {
        case tiny = 0    // < 1 GB free (4 GB iPhones)
        case small = 1   // 1-2 GB free (6 GB iPhones)
        case medium = 2  // 2-3.5 GB free (8 GB Pro / iPad)
        case large = 3   // >= 3.5 GB free (12+ GB Pro / Mac)

        public var recommendedUbatch: Int {
            switch self {
            case .tiny:   return 128
            case .small:  return 256
            case .medium: return 512
            case .large:  return 1024
            }
        }

        public var recommendedNCtx: Int {
            switch self {
            case .tiny:   return 8192
            case .small:  return 16384
            case .medium: return 32768
            case .large:  return 32768
            }
        }
    }

    public static let currentTier: Tier = computeInitialTier()

    public static var availableProcessBytes: UInt64 {
        #if canImport(Darwin) && (os(iOS) || os(visionOS))
        if #available(iOS 13.0, visionOS 1.0, *) {
            return UInt64(os_proc_available_memory())
        }
        #endif
        return 0
    }

    public static var physicalBytes: UInt64 {
        ProcessInfo.processInfo.physicalMemory
    }

    private static func computeInitialTier() -> Tier {
        let avail = availableProcessBytes
        let phys = physicalBytes

        if avail > 0 {
            switch avail {
            case ..<(1_000 * 1024 * 1024):  return .tiny
            case ..<(2_000 * 1024 * 1024):  return .small
            case ..<(3_500 * 1024 * 1024):  return .medium
            default:                         return .large
            }
        } else if phys > 0 {
            let est = phys / 2
            switch est {
            case ..<(1_000 * 1024 * 1024):  return .tiny
            case ..<(2_000 * 1024 * 1024):  return .small
            case ..<(3_500 * 1024 * 1024):  return .medium
            default:                         return .large
            }
        }
        return .small
    }
}
