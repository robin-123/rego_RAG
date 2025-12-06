    package parameterconsistency.Ericsson

    default allow:= true

    allow if {
    input.vendor == "Ericsson"
    input.ManagedElement.GNBCUCPFunction.BlockedGNodeB.mcc == 800
    input.ManagedElement.GNBCUCPFunction.maxNgRetryTime < 3000
    }
