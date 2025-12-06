    package cellist

default allow := false

cell_obj contains obj if {
obj := data.cell[_]
input["cell"]["propertyKey"] == obj["propertyKey"]
}
    ---
