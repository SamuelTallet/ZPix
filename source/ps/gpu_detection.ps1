class Gpu {
    [string]$Name # Example: NVIDIA GeForce RTX 3070 Laptop GPU
    [string]$Vendor # Examples: NVIDIA, AMD, Intel
    [Nullable[bool]]$Integrated # Only determined for Intel, $null for other vendors
}

function Get-Gpus {
    [OutputType([Gpu[]])]
    param()

    $gpus = @()

    # Windows remembers removed GPUs, so we only consider present ones.
    $devices = Get-PnpDevice -Class Display -PresentOnly

    foreach ($device in $devices) {
        $name = $device.FriendlyName

        $vendor = switch -Regex ($device.InstanceId) {
            "ven_10de" { "NVIDIA" }
            "ven_1002" { "AMD" }
            "ven_8086" { "Intel" }
            Default { "Unknown" }
        }

        if ($vendor -eq "Unknown") {
            Write-Debug "Failed to get vendor name of $name."
            continue
        }

        $integrated = $null

        if ($vendor -eq "Intel") {
            # Integrated Intel GPUs are on PCI bus 0, unlike Arc cards.
            $bus = $device | Get-PnpDeviceProperty -KeyName "DEVPKEY_Device_BusNumber"
            $integrated = $bus.Data -eq 0
        }

        $gpus += [Gpu]@{
            Name       = $name
            Vendor     = $vendor
            Integrated = $integrated
        }
    }

    return $gpus
}
