    package cellist

    default allow := false

    cell_obj contains obj if {
    input.MOType ="cell"
    obj := data.cell[_]
    input.Inventory.network.cells.cell.mcc == obj["mcc"]
    }