.cpu _6502
.label dj_L209B = $209B
.label dj_L20DE = $20DE
.label dj_L2235 = $2235
.label dj_L22BD = $22BD
.label dj_L2300 = $2300
.label dj_cell = $34
.label dj_table = $1234

        *=$2000
        brk
        ora (dj_cell,x)
        .byte $02  // JAM
        slo (dj_cell,x)
        nop dj_cell
        ora dj_cell
        asl dj_cell
        slo dj_cell
        php
        ora #$34
        asl
        anc #$34
        nop.abs dj_cell
        ora.abs dj_cell
        asl.abs dj_cell
        slo.abs dj_cell
        bpl dj_L2056
        ora (dj_cell),y
        .byte $12  // JAM
        slo (dj_cell),y
        nop dj_cell,x
        ora dj_cell,x
        asl dj_cell,x
        slo dj_cell,x
        clc
        ora dj_cell,y
        .byte $1A  // NOP
        slo dj_cell,y
        nop.abs dj_cell,x
        ora.abs dj_cell,x
        asl.abs dj_cell,x
        slo.abs dj_cell,x
        jsr dj_cell
        and (dj_cell,x)
        .byte $22  // JAM
        rla (dj_cell,x)
        bit dj_cell
        and dj_cell
        rol dj_cell
        rla dj_cell
        plp
        and #$34
dj_L2056:
        rol
        anc2 #$34
        bit.abs dj_cell
        and.abs dj_cell
        rol.abs dj_cell
        rla.abs dj_cell
        bmi dj_L209B
        and (dj_cell),y
        .byte $32  // JAM
        rla (dj_cell),y
        .byte $34,$34  // NOP $34,X
        and dj_cell,x
        rol dj_cell,x
        rla dj_cell,x
        sec
        and dj_cell,y
        .byte $3A  // NOP
        rla dj_cell,y
        .byte $3C,$34,$00  // NOP $0034,X
        and.abs dj_cell,x
        rol.abs dj_cell,x
        rla.abs dj_cell,x
        rti
        eor (dj_cell,x)
        .byte $42  // JAM
        sre (dj_cell,x)
        .byte $44,$34  // NOP $34
        eor dj_cell
        lsr dj_cell
        sre dj_cell
        pha
        eor #$34
        lsr
dj_L209A:
        alr #$34
        jmp dj_cell
        eor.abs dj_cell
        lsr.abs dj_cell
        sre.abs dj_cell
        bvc dj_L20DE
        eor (dj_cell),y
        .byte $52  // JAM
        sre (dj_cell),y
        .byte $54,$34  // NOP $34,X
        eor dj_cell,x
        lsr dj_cell,x
        sre dj_cell,x
        cli
        eor dj_cell,y
        .byte $5A  // NOP
        sre dj_cell,y
        .byte $5C,$34,$00  // NOP $0034,X
        eor.abs dj_cell,x
        lsr.abs dj_cell,x
        sre.abs dj_cell,x
        rts
        adc (dj_cell,x)
        .byte $62  // JAM
        rra (dj_cell,x)
        .byte $64,$34  // NOP $34
        adc dj_cell
        ror dj_cell
        rra dj_cell
        pla
        adc #$34
        ror
dj_L20DD:
        arr #$34
        jmp (dj_cell)
        adc.abs dj_cell
        ror.abs dj_cell
        rra.abs dj_cell
        bvs dj_L2121
        adc (dj_cell),y
        .byte $72  // JAM
        rra (dj_cell),y
        .byte $74,$34  // NOP $34,X
        adc dj_cell,x
        ror dj_cell,x
        rra dj_cell,x
        sei
        adc dj_cell,y
        .byte $7A  // NOP
        rra dj_cell,y
        .byte $7C,$34,$00  // NOP $0034,X
        adc.abs dj_cell,x
        ror.abs dj_cell,x
        rra.abs dj_cell,x
        nop #$34
        sta (dj_cell,x)
        .byte $82,$34  // NOP #$34
        sax (dj_cell,x)
        sty dj_cell
        sta dj_cell
        stx dj_cell
        sax dj_cell
        dey
        .byte $89,$34  // NOP #$34
dj_L2121:
        txa
        xaa #$34
        sty.abs dj_cell
        sta.abs dj_cell
        stx.abs dj_cell
        sax.abs dj_cell
        bcc dj_L2166
        sta (dj_cell),y
        .byte $92  // JAM
        ahx (dj_cell),y
        sty dj_cell,x
        sta dj_cell,x
        stx dj_cell,y
        sax dj_cell,y
        tya
        sta dj_cell,y
        txs
        tas dj_cell,y
        shy dj_cell,x
        sta.abs dj_cell,x
        shx dj_cell,y
        ahx dj_cell,y
        ldy #$34
        lda (dj_cell,x)
        ldx #$34
        lax (dj_cell,x)
        ldy dj_cell
        lda dj_cell
        ldx dj_cell
        lax dj_cell
        tay
        lda #$34
dj_L2166:
        tax
        lax #$34
        ldy.abs dj_cell
        lda.abs dj_cell
        ldx.abs dj_cell
        lax.abs dj_cell
        bcs dj_L21AB
        lda (dj_cell),y
        .byte $B2  // JAM
        lax (dj_cell),y
        ldy dj_cell,x
        lda dj_cell,x
        ldx dj_cell,y
        lax dj_cell,y
        clv
        lda dj_cell,y
        tsx
        las dj_cell,y
        ldy.abs dj_cell,x
        lda.abs dj_cell,x
        ldx.abs dj_cell,y
        lax.abs dj_cell,y
        cpy #$34
        cmp (dj_cell,x)
        .byte $C2,$34  // NOP #$34
        dcp (dj_cell,x)
        cpy dj_cell
        cmp dj_cell
        dec dj_cell
        dcp dj_cell
        iny
        cmp #$34
dj_L21AB:
        dex
        axs #$34
        cpy.abs dj_cell
        cmp.abs dj_cell
        dec.abs dj_cell
        dcp.abs dj_cell
        bne dj_L21F0
        cmp (dj_cell),y
        .byte $D2  // JAM
        dcp (dj_cell),y
        .byte $D4,$34  // NOP $34,X
        cmp dj_cell,x
        dec dj_cell,x
        dcp dj_cell,x
        cld
        cmp dj_cell,y
        .byte $DA  // NOP
        dcp dj_cell,y
        .byte $DC,$34,$00  // NOP $0034,X
        cmp.abs dj_cell,x
        dec.abs dj_cell,x
        dcp.abs dj_cell,x
        cpx #$34
        sbc (dj_cell,x)
        .byte $E2,$34  // NOP #$34
        isc (dj_cell,x)
        cpx dj_cell
        sbc dj_cell
        inc dj_cell
        isc dj_cell
        inx
        sbc #$34
dj_L21F0:
        nop
        sbc2 #$34
        cpx.abs dj_cell
        sbc.abs dj_cell
        inc.abs dj_cell
        isc.abs dj_cell
        beq dj_L2235
        sbc (dj_cell),y
        .byte $F2  // JAM
        isc (dj_cell),y
        .byte $F4,$34  // NOP $34,X
        sbc dj_cell,x
        inc dj_cell,x
        isc dj_cell,x
        sed
        sbc dj_cell,y
        .byte $FA  // NOP
        isc dj_cell,y
        .byte $FC,$34,$00  // NOP $0034,X
        sbc.abs dj_cell,x
        inc.abs dj_cell,x
        isc.abs dj_cell,x
        brk
        ora (dj_cell,x)
        .byte $02  // JAM
        slo (dj_cell,x)
        nop dj_cell
        ora dj_cell
        asl dj_cell
        slo dj_cell
        php
        ora #$34
        asl
dj_L2234:
        anc #$34
        nop dj_table
        ora dj_table
        asl dj_table
        slo dj_table
        bpl dj_L2278
        ora (dj_cell),y
        .byte $12  // JAM
        slo (dj_cell),y
        nop dj_cell,x
        ora dj_cell,x
        asl dj_cell,x
        slo dj_cell,x
        clc
        ora dj_table,y
        .byte $1A  // NOP
        slo dj_table,y
        nop dj_table,x
        ora dj_table,x
        asl dj_table,x
        slo dj_table,x
        jsr dj_table
        and (dj_cell,x)
        .byte $22  // JAM
        rla (dj_cell,x)
        bit dj_cell
        and dj_cell
        rol dj_cell
        rla dj_cell
        plp
        and #$34
dj_L2278:
        rol
        anc2 #$34
        bit dj_table
        and dj_table
        rol dj_table
        rla dj_table
        bmi dj_L22BD
        and (dj_cell),y
        .byte $32  // JAM
        rla (dj_cell),y
        .byte $34,$34  // NOP $34,X
        and dj_cell,x
        rol dj_cell,x
        rla dj_cell,x
        sec
        and dj_table,y
        .byte $3A  // NOP
        rla dj_table,y
        .byte $3C,$34,$12  // NOP $1234,X
        and dj_table,x
        rol dj_table,x
        rla dj_table,x
        rti
        eor (dj_cell,x)
        .byte $42  // JAM
        sre (dj_cell,x)
        .byte $44,$34  // NOP $34
        eor dj_cell
        lsr dj_cell
        sre dj_cell
        pha
        eor #$34
        lsr
dj_L22BC:
        alr #$34
        jmp dj_table
        eor dj_table
        lsr dj_table
        sre dj_table
        bvc dj_L2300
        eor (dj_cell),y
        .byte $52  // JAM
        sre (dj_cell),y
        .byte $54,$34  // NOP $34,X
        eor dj_cell,x
        lsr dj_cell,x
        sre dj_cell,x
        cli
        eor dj_table,y
        .byte $5A  // NOP
        sre dj_table,y
        .byte $5C,$34,$12  // NOP $1234,X
        eor dj_table,x
        lsr dj_table,x
        sre dj_table,x
        rts
        adc (dj_cell,x)
        .byte $62  // JAM
        rra (dj_cell,x)
        .byte $64,$34  // NOP $34
        adc dj_cell
        ror dj_cell
        rra dj_cell
        pla
        adc #$34
        ror
dj_L22FF:
        arr #$34
        jmp (dj_table)
        adc dj_table
        ror dj_table
        rra dj_table
        bvs dj_L2343
        adc (dj_cell),y
        .byte $72  // JAM
        rra (dj_cell),y
        .byte $74,$34  // NOP $34,X
        adc dj_cell,x
        ror dj_cell,x
        rra dj_cell,x
        sei
        adc dj_table,y
        .byte $7A  // NOP
        rra dj_table,y
        .byte $7C,$34,$12  // NOP $1234,X
        adc dj_table,x
        ror dj_table,x
        rra dj_table,x
        nop #$34
        sta (dj_cell,x)
        .byte $82,$34  // NOP #$34
        sax (dj_cell,x)
        sty dj_cell
        sta dj_cell
        stx dj_cell
        sax dj_cell
        dey
        .byte $89,$34  // NOP #$34
dj_L2343:
        txa
        xaa #$34
        sty dj_table
        sta dj_table
        stx dj_table
        sax dj_table
        bcc dj_L2388
        sta (dj_cell),y
        .byte $92  // JAM
        ahx (dj_cell),y
        sty dj_cell,x
        sta dj_cell,x
        stx dj_cell,y
        sax dj_cell,y
        tya
        sta dj_table,y
        txs
        tas dj_table,y
        shy dj_table,x
        sta dj_table,x
        shx dj_table,y
        ahx dj_table,y
        ldy #$34
        lda (dj_cell,x)
        ldx #$34
        lax (dj_cell,x)
        ldy dj_cell
        lda dj_cell
        ldx dj_cell
        lax dj_cell
        tay
        lda #$34
dj_L2388:
        tax
        lax #$34
        ldy dj_table
        lda dj_table
        ldx dj_table
        lax dj_table
        bcs dj_L23CD
        lda (dj_cell),y
        .byte $B2  // JAM
        lax (dj_cell),y
        ldy dj_cell,x
        lda dj_cell,x
        ldx dj_cell,y
        lax dj_cell,y
        clv
        lda dj_table,y
        tsx
        las dj_table,y
        ldy dj_table,x
        lda dj_table,x
        ldx dj_table,y
        lax dj_table,y
        cpy #$34
        cmp (dj_cell,x)
        .byte $C2,$34  // NOP #$34
        dcp (dj_cell,x)
        cpy dj_cell
        cmp dj_cell
        dec dj_cell
        dcp dj_cell
        iny
        cmp #$34
dj_L23CD:
        dex
        axs #$34
        cpy dj_table
        cmp dj_table
        dec dj_table
        dcp dj_table
        bne dj_L2412
        cmp (dj_cell),y
        .byte $D2  // JAM
        dcp (dj_cell),y
        .byte $D4,$34  // NOP $34,X
        cmp dj_cell,x
        dec dj_cell,x
        dcp dj_cell,x
        cld
        cmp dj_table,y
        .byte $DA  // NOP
        dcp dj_table,y
        .byte $DC,$34,$12  // NOP $1234,X
        cmp dj_table,x
        dec dj_table,x
        dcp dj_table,x
        cpx #$34
        sbc (dj_cell,x)
        .byte $E2,$34  // NOP #$34
        isc (dj_cell,x)
        cpx dj_cell
        sbc dj_cell
        inc dj_cell
        isc dj_cell
        inx
        sbc #$34
dj_L2412:
        nop
        sbc2 #$34
        cpx dj_table
        sbc dj_table
        inc dj_table
        isc dj_table
        beq $2457
        sbc (dj_cell),y
        .byte $F2  // JAM
        isc (dj_cell),y
        .byte $F4,$34  // NOP $34,X
        sbc dj_cell,x
        inc dj_cell,x
        isc dj_cell,x
        sed
        sbc dj_table,y
        .byte $FA  // NOP
        isc dj_table,y
        .byte $FC,$34,$12  // NOP $1234,X
        sbc dj_table,x
        inc dj_table,x
        isc dj_table,x
